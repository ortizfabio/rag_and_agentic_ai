from typing import Literal

from langchain_core.messages import ToolCall
from langchain_llm import get_llm
from pydantic import BaseModel, Field


class TwoOperands(BaseModel):
    a: float

    b: float


class AddInput(TwoOperands):
    operation: Literal['add']


class SubtractInput(TwoOperands):
    operation: Literal['subtract']


class MultiplyInput(TwoOperands):
    operation: Literal['multiply']


class MathOutput(BaseModel):
    result: float


# Tool Functions Using Pydantic Models

def add_tool(data: AddInput) -> MathOutput:
    return MathOutput(result=data.a + data.b)


def subtract_tool(data: SubtractInput) -> MathOutput:
    return MathOutput(result=data.a - data.b)

def multiply_tool(data: MultiplyInput) -> MathOutput:
    return MathOutput(result=data.a * data.b)


# Dispatching Tool Calls from JSON Input

incoming_json = '{"a": 7, "b": 3, "operation": "subtract"}'


def dispatch_tool(json_payload: str) -> str:
    base = SubtractInput.model_validate_json(json_payload)

    if base.operation == "add":

        output = add_tool(AddInput.model_validate_json(json_payload))

    elif base.operation == "subtract":

        output = subtract_tool(SubtractInput.model_validate_json(json_payload))

    elif base.operation == "multiply":

        output = multiply_tool(MultiplyInput.model_validate_json(json_payload))

    else:

        raise ValueError("Unsupported operation")

    return output.model_dump_json()


result_json = dispatch_tool(incoming_json)

print(result_json)  # {"result": 4.0}

# Define a schema with Literal to restrict operation types

class CalculatorSchema(BaseModel):
    """Perform an arithmetic operation on two numbers."""

    operation: Literal['add', 'subtract', 'multiply', 'divide'] = Field(
        description="The arithmetic operation to perform"
    )
    a: float = Field(description="First number")
    b: float = Field(description="Second number")

llm = get_llm("llama3.1:8b", model_provider="ollama", temperature=0)
calculator_llm = llm.bind_tools(tools=[CalculatorSchema])


def invoke_calculator_tool(prompt: str) -> ToolCall:
    response = calculator_llm.invoke(prompt)
    if not response.tool_calls:
        raise RuntimeError(
            f"The model did not return a calculator tool call: {response.content!r}"
        )
    return response.tool_calls[0]


response1 = invoke_calculator_tool("Use CalculatorSchema to add 15 and 23.")
print(response1["name"], response1["args"])


response2 = invoke_calculator_tool("Use CalculatorSchema to multiply 7 by 8.")
print(response2["name"], response2["args"])
