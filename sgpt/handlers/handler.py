import json
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

from ..cache import Cache
from ..config import cfg
from ..function import get_function
from ..printer import MarkdownPrinter, Printer, TextPrinter
from ..role import DefaultRoles, SystemRole

completion: Callable[..., Any] = lambda *args, **kwargs: Generator[Any, None, None]

base_url = cfg.get("API_BASE_URL")
use_litellm = cfg.get("USE_LITELLM") == "true"
additional_kwargs = {
    "timeout": int(cfg.get("REQUEST_TIMEOUT")),
    "api_key": cfg.get("OPENAI_API_KEY"),
    "base_url": None if base_url == "default" else base_url,
}

# Initialize clients based on configuration
openai_client = None
anthropic_client = None

if use_litellm:
    import litellm  # type: ignore

    completion = litellm.completion
    litellm.suppress_debug_info = True
    additional_kwargs.pop("api_key")
else:
    from openai import OpenAI

    openai_client = OpenAI(**additional_kwargs)  # type: ignore
    completion = openai_client.chat.completions.create
    additional_kwargs = {}

    # Initialize Anthropic client if API key is available
    anthropic_api_key = cfg.get("ANTHROPIC_API_KEY") if cfg.get("ANTHROPIC_API_KEY") else None
    if anthropic_api_key:
        try:
            from anthropic import Anthropic
            anthropic_client = Anthropic(api_key=anthropic_api_key)
        except ImportError:
            # Anthropic SDK not installed
            pass


def is_anthropic_model(model: str) -> bool:
    """Check if the model is an Anthropic Claude model."""
    return model.startswith("claude-")


def convert_tools_to_anthropic(openai_tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Convert OpenAI tool format to Anthropic tool format."""
    if not openai_tools:
        return None

    anthropic_tools = []
    for tool in openai_tools:
        if tool.get("type") == "function":
            function = tool.get("function", {})
            anthropic_tool = {
                "name": function.get("name"),
                "description": function.get("description", ""),
                "input_schema": function.get("parameters", {}),
            }
            anthropic_tools.append(anthropic_tool)

    return anthropic_tools if anthropic_tools else None


def convert_messages_to_anthropic(messages: List[Dict[str, Any]]) -> tuple[Optional[str], List[Dict[str, Any]]]:
    """
    Convert OpenAI message format to Anthropic format.
    Returns (system_message, converted_messages).
    """
    system_message = None
    converted_messages = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role == "system":
            # Anthropic uses a separate system parameter
            system_message = content
        elif role == "assistant":
            # Check if there are tool calls
            tool_calls = message.get("tool_calls")
            if tool_calls:
                # Convert tool calls to Anthropic format
                content_blocks = []
                if message.get("content"):
                    content_blocks.append({"type": "text", "text": message["content"]})

                for tool_call in tool_calls:
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tool_call.get("id", ""),
                        "name": tool_call["function"]["name"],
                        "input": json.loads(tool_call["function"]["arguments"]),
                    })

                converted_messages.append({
                    "role": "assistant",
                    "content": content_blocks,
                })
            else:
                converted_messages.append({
                    "role": "assistant",
                    "content": content or "",
                })
        elif role == "tool" or role == "function":
            # Convert tool/function response to Anthropic format
            converted_messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id", message.get("name", "")),
                    "content": content or "",
                }],
            })
        else:
            # User message
            converted_messages.append({
                "role": role,
                "content": content or "",
            })

    return system_message, converted_messages


class Handler:
    cache = Cache(int(cfg.get("CACHE_LENGTH")), Path(cfg.get("CACHE_PATH")))

    def __init__(self, role: SystemRole, markdown: bool) -> None:
        self.role = role

        api_base_url = cfg.get("API_BASE_URL")
        self.base_url = None if api_base_url == "default" else api_base_url
        self.timeout = int(cfg.get("REQUEST_TIMEOUT"))

        self.markdown = "APPLY MARKDOWN" in self.role.role and markdown
        self.code_theme, self.color = cfg.get("CODE_THEME"), cfg.get("DEFAULT_COLOR")

    @property
    def printer(self) -> Printer:
        return (
            MarkdownPrinter(self.code_theme)
            if self.markdown
            else TextPrinter(self.color)
        )

    def make_messages(self, prompt: str) -> List[Dict[str, str]]:
        raise NotImplementedError

    def handle_function_call(
        self,
        messages: List[dict[str, Any]],
        name: str,
        arguments: str,
    ) -> Generator[str, None, None]:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "function_call": {"name": name, "arguments": arguments},
            }
        )

        if messages and messages[-1]["role"] == "assistant":
            yield "\n"

        dict_args = json.loads(arguments)
        joined_args = ", ".join(f'{k}="{v}"' for k, v in dict_args.items())
        yield f"> @FunctionCall `{name}({joined_args})` \n\n"

        result = get_function(name)(**dict_args)
        if cfg.get("SHOW_FUNCTIONS_OUTPUT") == "true":
            yield f"```text\n{result}\n```\n"
        messages.append({"role": "function", "content": result, "name": name})

    def get_completion_anthropic(
        self,
        model: str,
        temperature: float,
        top_p: float,
        messages: List[Dict[str, Any]],
        functions: Optional[List[Dict[str, str]]],
    ) -> Generator[str, None, None]:
        """Get completion from Anthropic API."""
        if not anthropic_client:
            raise RuntimeError(
                "Anthropic client not initialized. Please set ANTHROPIC_API_KEY "
                "in your config file or environment variables."
            )

        # Convert messages and extract system message
        system_message, anthropic_messages = convert_messages_to_anthropic(messages)

        # Convert tools if present
        anthropic_tools = convert_tools_to_anthropic(functions)

        # Prepare API call parameters
        api_params: Dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "temperature": temperature,
            "top_p": top_p,
            "messages": anthropic_messages,
            "stream": True,
        }

        if system_message:
            api_params["system"] = system_message

        if anthropic_tools:
            api_params["tools"] = anthropic_tools

        try:
            response = anthropic_client.messages.stream(**api_params)

            with response as stream:
                for event in stream:
                    if hasattr(event, "type"):
                        if event.type == "content_block_start":
                            if hasattr(event, "content_block"):
                                block = event.content_block
                                if block.type == "tool_use":
                                    # Tool use started
                                    pass
                        elif event.type == "content_block_delta":
                            if hasattr(event, "delta"):
                                delta = event.delta
                                if delta.type == "text_delta":
                                    yield delta.text
                        elif event.type == "message_stop":
                            # Check if we need to handle tool use
                            if hasattr(stream, "get_final_message"):
                                final_message = stream.get_final_message()
                                if final_message.stop_reason == "tool_use":
                                    # Handle tool calls
                                    for block in final_message.content:
                                        if block.type == "tool_use":
                                            yield "\n"
                                            tool_name = block.name
                                            tool_input = block.input
                                            tool_id = block.id

                                            # Format tool call for display
                                            joined_args = ", ".join(
                                                f'{k}="{v}"' for k, v in tool_input.items()
                                            )
                                            yield f"> @FunctionCall `{tool_name}({joined_args})` \n\n"

                                            # Execute the function
                                            result = get_function(tool_name)(**tool_input)
                                            if cfg.get("SHOW_FUNCTIONS_OUTPUT") == "true":
                                                yield f"```text\n{result}\n```\n"

                                            # Add tool use and result to messages
                                            messages.append({
                                                "role": "assistant",
                                                "content": [{
                                                    "type": "tool_use",
                                                    "id": tool_id,
                                                    "name": tool_name,
                                                    "input": tool_input,
                                                }],
                                            })
                                            messages.append({
                                                "role": "user",
                                                "content": [{
                                                    "type": "tool_result",
                                                    "tool_use_id": tool_id,
                                                    "content": result,
                                                }],
                                            })

                                    # Recursively call for next completion with tool results
                                    yield from self.get_completion_anthropic(
                                        model=model,
                                        temperature=temperature,
                                        top_p=top_p,
                                        messages=messages,
                                        functions=functions,
                                    )
                                    return
        except KeyboardInterrupt:
            pass

    @cache
    def get_completion(
        self,
        model: str,
        temperature: float,
        top_p: float,
        messages: List[Dict[str, Any]],
        functions: Optional[List[Dict[str, str]]],
    ) -> Generator[str, None, None]:
        # Check if this is an Anthropic model
        if is_anthropic_model(model) and not use_litellm:
            yield from self.get_completion_anthropic(
                model=model,
                temperature=temperature,
                top_p=top_p,
                messages=messages,
                functions=functions,
            )
            return

        # Original OpenAI/LiteLLM logic
        name = arguments = ""
        is_shell_role = self.role.name == DefaultRoles.SHELL.value
        is_code_role = self.role.name == DefaultRoles.CODE.value
        is_dsc_shell_role = self.role.name == DefaultRoles.DESCRIBE_SHELL.value
        if is_shell_role or is_code_role or is_dsc_shell_role:
            functions = None

        if functions:
            additional_kwargs["tool_choice"] = "auto"
            additional_kwargs["tools"] = functions
            additional_kwargs["parallel_tool_calls"] = False

        response = completion(
            model=model,
            temperature=temperature,
            top_p=top_p,
            messages=messages,
            stream=True,
            **additional_kwargs,
        )

        try:
            for chunk in response:
                delta = chunk.choices[0].delta

                # LiteLLM uses dict instead of Pydantic object like OpenAI does.
                tool_calls = (
                    delta.get("tool_calls") if use_litellm else delta.tool_calls
                )
                if tool_calls:
                    for tool_call in tool_calls:
                        if tool_call.function.name:
                            name = tool_call.function.name
                        if tool_call.function.arguments:
                            arguments += tool_call.function.arguments
                if chunk.choices[0].finish_reason == "tool_calls":
                    yield from self.handle_function_call(messages, name, arguments)
                    yield from self.get_completion(
                        model=model,
                        temperature=temperature,
                        top_p=top_p,
                        messages=messages,
                        functions=functions,
                        caching=False,
                    )
                    return

                yield delta.content or ""
        except KeyboardInterrupt:
            response.close()

    def handle(
        self,
        prompt: str,
        model: str,
        temperature: float,
        top_p: float,
        caching: bool,
        functions: Optional[List[Dict[str, str]]] = None,
        **kwargs: Any,
    ) -> str:
        disable_stream = cfg.get("DISABLE_STREAMING") == "true"
        messages = self.make_messages(prompt.strip())
        generator = self.get_completion(
            model=model,
            temperature=temperature,
            top_p=top_p,
            messages=messages,
            functions=functions,
            caching=caching,
            **kwargs,
        )
        return self.printer(generator, not disable_stream)
