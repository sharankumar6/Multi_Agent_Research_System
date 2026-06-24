from agents import search_agent, reader_agent, writer_chain, critic_chain


def run_research_pipeline(topic: str) -> dict:

    state = {}

    # Step 1: Search Agent Working
    print("\n" + "="*50)
    print(" Step 1: SEARCH AGENT STARTED WORKING...")
    print("="*50)

    agent_search = search_agent()
    search_result = agent_search.invoke({
        "messages" : [("user", f"Find Recent,  reliable and detailed information about: {topic}")]
    })
    state["search_results"] = search_result['messages'][-1].content # saving in state = {} as "search_results"

    print("\n Search Results :", state["search_results"])



    # Step 2: Reader Agent working
    print("\n" + "="*50)
    print(" Step 2: READER AGENT IS SCRAPING TOP RESOURCES ")
    print("="*50)

    agent_reader = reader_agent()
    reader_result = agent_reader.invoke({
        "messages": [("user",
            f"Based on the following search results about '{topic}',"
            f"pick the most relevant URL and scrape it for deeper content.\n\n"
            f"Search Results:\n{state['search_results'][:800]}"
        )]
    })

    state["scrapped_content"] = reader_result['messages'][-1].content

    print("\n Scrapped Content :", state["scrapped_content"])



    # Step 3: Writer Chain
    print("\n" + "="*50)
    print(" Step 3: WRITER IS DRAFTING THE REPORT")
    print("="*50)

    research_combined = (
        f"SEARCH RESULT : \n {state['search_results']} \n\n"
        f"DETAILED CONTENT : \n {state['scrapped_content']} \n\n"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })
    print("\n Final Report :", state["report"])




    # Step 4: Critic Chain
    print("\n" + "="*50)
    print(" Step 4: CRITIC IS REVIEWING THE REPORT")
    print("="*50)

    state["feedback"] = critic_chain.invoke({
        f"REPORT : \n {state['report']} \n\n"
    })
    print("\n Critic Report :", state["feedback"])

    return state


if __name__== "__main__":
    topic = input("\n Enter the Research Topic:")
    run_research_pipeline(topic=topic)




