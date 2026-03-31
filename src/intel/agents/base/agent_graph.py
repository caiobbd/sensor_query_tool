"""
Graph structure to manage and execute multiple IntelAgents with dependencies.
"""

from datetime import datetime

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver
from langfuse import Langfuse, propagate_attributes

from intel.models.analysis_context import AnalysisContext
from intel.agents.base.intel_agent import IntelAgent
from intel.agents.base.data_models import AgentState, AgentStatus, AnalysisResult

from intel.utils.agents.helpers import sanitize_analysis_context


class AgentsGraph:
    """
    AgentsGraph manages and executes a collection of IntelAgents with defined dependencies.
    It constructs a state graph where each agent is a node, and edges represent execution flow
    based on agent dependencies. The graph can be executed to process an initial AgentState,
    producing a comprehensive AnalysisResult.
    """

    def __init__(self, name: str, agents: list[IntelAgent], langfuse_client: Langfuse | None = None) -> None:
        """
        Initialize the AgentsGraph with a name, list of agents, and optional Langfuse client.

        Args:
            name (str): Name of the agent graph.
            agents (list[IntelAgent]): List of IntelAgent instances to include in the graph.
            langfuse_client (Langfuse | None): Optional Langfuse client for tracing.
        """
        
        self.name = name
        self.agents = agents
        self.langfuse_client = langfuse_client

    @classmethod
    def build(cls, name, agents, langfuse_client: Langfuse | None = None) -> "AgentsGraph":
        """
        Factory method to build graph from agents.
        """

        return cls(name, agents, langfuse_client)
    
    def graph(self) -> CompiledStateGraph:
        """
        Construct and return the state graph representing agent execution flow.
        """

        graph = StateGraph(AgentState)

        for agent in self.agents:
            graph.add_node(agent.spec.agent_name, agent.run)

        def route_agents(state: AgentState) -> str:
            # If execution should stop, end the graph
            if state.should_stop:
                return END
            
            ready_agents = []

            for agent in self.agents:
                name = agent.spec.agent_name

                # If agent already runned, skip
                if name in state.previous_agents:
                    continue

                dependencies_ready = all(
                    dep in state.agent_results for dep in agent.spec.depends_on 
                )

                if not dependencies_ready:
                    continue

                activation = getattr(agent.spec, "activation", None)
                if activation and not activation(state):
                    continue
                
                if dependencies_ready:
                    ready_agents.append(name)
            
            if not ready_agents:
                return END

            return ready_agents[0]
        
        def process_agent_result(agent_name: str, state: AgentState) -> AgentState:
            """
            Process agent result and check stopping conditions.
            """
            
            agent_spec = next((a.spec for a in self.agents if a.spec.agent_name == agent_name), None)
            
            if agent_spec and agent_spec.stopping_condition:
                agent_result = state.agent_results.get(agent_name)
                
                if agent_result and agent_spec.stopping_condition(agent_result):
                    state = state.model_copy(should_stop=True)
            
            return state

        graph.add_conditional_edges(START, route_agents)

        for agent in self.agents:
            # After agent execution, check stopping condition
            graph.add_node(f"{agent.spec.agent_name}_check_stop", lambda s, an=agent.spec.agent_name: process_agent_result(an, s))
            # Add edge from agent to check_stop node
            graph.add_edge(agent.spec.agent_name, f"{agent.spec.agent_name}_check_stop")
            # Add conditional edge from check_stop to routing
            graph.add_conditional_edges(f"{agent.spec.agent_name}_check_stop", route_agents)

        memory = MemorySaver()
        
        return graph.compile(checkpointer=memory)

    def build_output(self, final_state: dict) -> AnalysisResult:
        """
        Build AnalysisResult from final agent state.
        """

        output = AnalysisResult(**final_state["analysis_context"].model_dump())
        
        # Add agent results
        output.agents_execution = [
            {
                "agent": name,
                "result": result,
                "timestamp": datetime.now().isoformat()
            }
            for name, result in final_state["agent_results"].items()
        ]
        
        # Compile final analysis
        if final_state["analyses"]:
            output.final_analysis = "\n\n".join([
                f"## {agent}\n{analysis}"
                for agent, analysis in final_state["analyses"].items()
            ])

            if final_state["should_stop"]:
                output.final_analysis += "\n\nExecution stopped based on agent stopping condition."
        
        output.metadata = {
            "execution_id": final_state["execution_id"],
            "iterations": final_state["iteration"],
            "agents_executed": final_state["previous_agents"],
            "status": final_state["status"].value
        }

        return output
    
    def run(self, input_data: AnalysisContext) -> AnalysisResult:
        """
        Execute the agent graph starting from the given input state.

        Args:
            input_data (AnalysisContext): The initial analysis context to start the graph execution.

        Returns:
            AnalysisResult: The final analysis result after executing the graph.
        """

        initial_state = AgentState(
            analysis_context=sanitize_analysis_context(input_data),
            status=AgentStatus.RUNNING,
            max_iterations=sum(a.spec.max_iterations for a in self.agents)
        )
        session_id = initial_state.execution_id

        graph = self.graph()

        if not self.langfuse_client:
            final_state = graph.invoke(initial_state)
            output = self.build_output(final_state)
            
            return output
        
        # Create a parent observation/span for the graph session that will contain all agent traces
        with self.langfuse_client.start_as_current_observation(
            as_type="span",
            name=f"agents_graph:{self.name}",
            input={"execution_id": session_id, "agents": [a.spec.agent_name for a in self.agents]},
            metadata={
                "graph": self.name,
                "total_agents": len(self.agents),
                "execution_id": session_id
            }
        ) as graph_span:
            with propagate_attributes(session_id=session_id):
                final_state = graph.invoke(
                    initial_state,
                    config={
                        "configurable": {
                            "langfuse_trace_id": graph_span.trace_id,
                            "langfuse_parent_observation_id": graph_span.id,
                            "thread_id": session_id
                        }
                    }
                )

            output = self.build_output(final_state)
            graph_span.update(output=output.model_dump())

        return output
    