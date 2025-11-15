from  langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()

embedding=OpenAIEmbeddings(
            model="text-embedding-3-large"
        )

#  load index
# Load index for  bajaj
bajaj_vs = FAISS.load_local("Financial results_bajaj_faiss_index", embedding, allow_dangerous_deserialization=True)

# Load index for  ohl
ohl_vs = FAISS.load_local("OHL_AGM_2025_faiss_index", embedding, allow_dangerous_deserialization=True)

#  tool for hte pdf collection
bajaj_tool = Tool(
    name="Bajaj_Annual_Report",
    description="Use this for questions about the Bajaj annual report.",
    func=lambda q: "\n".join(
        d.page_content for d in bajaj_vs.similarity_search(q, k=4)
    )
)

ohl_tool = Tool(
    name="OHL_Report",
    description="Use this for questions about the OHL report.",
    func=lambda q: "\n".join(
        d.page_content for d in ohl_vs.similarity_search(q, k=4)
    )
)


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

router_agent = initialize_agent(
    tools=[bajaj_tool, ohl_tool],
    llm=llm,
    agent=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)

response = router_agent.run("What does the Bajaj report say about revenue growth?")
print(response)