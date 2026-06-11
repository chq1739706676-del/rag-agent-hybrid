from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

def tavily_init():

    tavily_tool = TavilySearch(
        max_results = 3,
        search_depth = "basic"
    )

    return tavily_tool