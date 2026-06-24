from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv
load_dotenv()


# Model Setup
llm = ChatMistralAI(model_name="mistral-medium-3-5", temperature=0)


# Creating 2 Agents
# 1st Agent
def search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

# 2nd agent
def reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )




# Creating 2 Chains: 
# Writer Chain and Critic Chain, 
    # using modern LCEL (LangChain Expression Language) pipe.

# Writer Chain: which takes all the research and writes the full report
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()



# Critic Chain: which reads the report and gives a score and feedback.
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()