
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from rich import print

# 1. Creating a tool
@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text."""
    return len(text)

tools = {
    "get_text_length": get_text_length
}

# 2. Creating LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# 3. Tool binding
llm_with_tool = llm.bind_tools([get_text_length])

message = []

prompt = input("You: ")
query = HumanMessage(content=prompt)
message.append(query)

result = llm_with_tool.invoke(message)
message.append(result)

# 4. Tool execution
for tool_call in result.tool_calls:
    tool_name = tool_call["name"]
    tool_message = tools[tool_name].invoke(tool_call["args"])

    message.append(
        ToolMessage(
            content=str(tool_message),
            tool_call_id=tool_call["id"]
        )
    )

# 5. Getting final response
result = llm_with_tool.invoke(message)

print(result.content)


