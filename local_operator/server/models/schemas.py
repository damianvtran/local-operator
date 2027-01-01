"""
Pydantic models for the Local Operator API.

This module contains all the Pydantic models used for request and response validation
in the Local Operator API.
"""

import re
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Dict, Generic, List, Optional, TypeVar
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

# AgentEditFields will be used in the routes module
from local_operator.jobs import JobResult, JobStatus
from local_operator.model.registry import ModelInfo, ProviderDetail
from local_operator.paths import default_agent_cwd
from local_operator.types import (  # Added ScheduleUnit
    CodeExecutionResult,
    ConversationRecord,
    ScheduleUnit,
)


class ChatOptions(BaseModel):
    """Options for controlling the chat generation.

    Attributes:
        temperature: Controls randomness in responses. Higher values like 0.8 make output more
            random, while lower values like 0.2 make it more focused and deterministic.
            Accepts 0.0-2.0, the range the vendors themselves document (Google states
            0.0-2.0 for Gemini, Qwen [0, 2)); omitted means the model's own family
            default applies rather than a value this app invents.
        top_p: Controls cumulative probability of tokens to sample from. Higher values (0.95) keep
            more options, lower values (0.1) are more selective. Default: 0.9
        top_k: Limits tokens to sample from at each step. Lower values (10) are more selective,
            higher values (100) allow more variety. Default: 40
        max_tokens: Maximum tokens to generate. Model may generate fewer if response completes
            before reaching limit. Omitting it does NOT leave the cap to the provider: the
            harness fills its own per-turn generation bound (the model's published output cap
            where that is smaller, otherwise the harness ceiling), so a caller that wants a
            different bound names it here. Must be 1 or greater: 0 used to mean "no cap", and on
            a model that advertises one it silently re-created an ask at the model's full
            advertised capability instead (agent review round 1, m3; QA round 1, Q4).
        stop: List of strings that will stop generation when encountered. Default: None
        frequency_penalty: Reduces repetition by lowering likelihood of repeated tokens.
            Range from -2.0 to 2.0. Default: 0.0
        presence_penalty: Increases diversity by lowering likelihood of prompt tokens.
            Range from -2.0 to 2.0. Default: 0.0
        seed: Random number seed for deterministic generation. Default: None
    """

    # Upper bound 2.0, not 1.0: the previous cap made a vendor-legal value
    # unrepresentable, so a caller asking for 1.5 on a Gemini model got a 422
    # from our own schema rather than an answer from the provider. top_p stays
    # at 1.0, which is a probability mass and genuinely cannot exceed it.
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_k: Optional[int] = None
    max_tokens: Optional[int] = Field(
        None,
        ge=1,
        description="Maximum tokens to generate. Model may generate fewer if response completes "
        "before reaching limit. Omitted, the harness fills its own per-turn generation bound "
        "(the model's published output cap where that is smaller) rather than leaving the cap "
        "to the provider. Must be 1 or greater.",
    )
    stop: Optional[List[str]] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    seed: Optional[int] = None


class ChatRequest(BaseModel):
    """Request body for chat generation endpoint.

    Attributes:
        hosting: Name of the hosting service to use for generation
        model: Name of the model to use for generation
        prompt: The prompt to generate a response for
        stream: Whether to stream the response token by token. Default: False
        context: Optional list of previous messages for context
        options: Optional generation parameters to override defaults
        attachments: Optional list of file paths (local or remote) to be used in the analysis.
            These files are expected to be publicly accessible.
    """

    hosting: str
    model: str
    prompt: str
    stream: bool = False
    context: Optional[List[ConversationRecord]] = None
    options: Optional[ChatOptions] = None
    attachments: Optional[List[str]] = None


class ChatStats(BaseModel):
    """Statistics about token usage for the chat request.

    Attributes:
        total_tokens: Total number of tokens used in prompt and completion
        prompt_tokens: Number of tokens in the prompt
        completion_tokens: Number of tokens in the completion
    """

    total_tokens: int
    prompt_tokens: int
    completion_tokens: int


class ChatResponse(BaseModel):
    """Response from chat generation endpoint.

    Attributes:
        response: The generated text response
        context: List of all messages including the new response
        stats: Token usage statistics
    """

    response: str
    context: List[ConversationRecord]
    stats: ChatStats


T = TypeVar("T")


class CRUDResponse(BaseModel, Generic[T]):
    """
    Standard response schema for CRUD operations.

    Attributes:
        status: HTTP status code
        message: Outcome message of the operation
        result: The resulting data, which can be an object, paginated list, or empty.
    """

    status: int
    message: str
    result: Optional[T] = None


class AgentAvatar(BaseModel):
    """An agent's stored profile picture, as listings carry it.

    Mirrors ``local_operator.agents.AgentAvatarMeta`` (the ``agent.yml`` block).
    A client builds the image URL as ``/v1/agents/{id}/avatar?v=<sha256>`` and
    never fetches per row just to learn whether a picture exists.
    """

    sha256: str = Field(..., description="Hex SHA-256 of the stored file; also its ETag.")
    mime: str = Field(..., description="image/png, or image/jpeg for the over-cap fallback.")
    bytes: int = Field(..., description="Stored file size in bytes.")
    updated_at: datetime = Field(..., description="When the picture was last set (UTC).")
    filename: Optional[str] = Field(
        None, description="Stored basename: avatar.png, or avatar.jpg for the over-cap fallback."
    )


class Agent(BaseModel):
    """Representation of an Agent."""

    id: str = Field(..., description="Unique identifier for the agent")
    name: str = Field(..., description="Agent's name")
    #: See ``local_operator.agents.AgentData.label``: the display spelling a
    #: listing paints while ``name`` stays the addressing key. The default AND
    #: the description both matter here: the plain ``= ""`` is what keeps a
    #: construction site out of pyright's way (a ``Field(...)`` assignment reads
    #: as a REQUIRED parameter for these models), while the ``Annotated``
    #: ``Field`` is what keeps the served OpenAPI documenting the field -- a
    #: bare ``label: str = ""`` documents nothing, which the UI lane consumes.
    label: Annotated[
        str,
        Field(
            description=(
                "The display label (free text, spaces allowed) that listings paint "
                "through the shared display rule; 'name' remains the addressing key. "
                "Empty derives from the name on the next write."
            )
        ),
    ] = ""
    #: The profile picture block, or ``null`` when the agent has none. A plain
    #: default for ``label``'s pyright reason, with the ``Annotated`` description
    #: so the served OpenAPI documents it.
    avatar: Annotated[
        Optional[AgentAvatar],
        Field(description="Profile picture metadata, or null when unset."),
    ] = None
    created_date: datetime = Field(..., description="The date when the agent was created")
    version: str = Field(..., description="The version of the agent")
    security_prompt: str = Field(
        "",
        description="The security prompt for the agent. Allows a user to explicitly "
        "specify the security context for the agent's code security checks.",
    )
    hosting: str = Field(
        "",
        description="The hosting environment for the agent. Defaults to ''.",
    )
    model: str = Field(
        "",
        description="The model to use for the agent. Defaults to ''.",
    )
    description: str = Field(
        "",
        description="A description of the agent. Defaults to ''.",
    )
    tags: Optional[List[str]] = Field(
        None,
        description="Tags for the agent. Defaults to an empty list.",
    )
    categories: Optional[List[str]] = Field(
        None,
        description="Categories for the agent. Defaults to an empty list.",
    )
    last_message: str = Field(
        "",
        description="The last message sent to the agent. Defaults to ''.",
    )
    last_message_datetime: datetime = Field(
        ...,
        description="The date and time of the last message sent to the agent.",
    )
    temperature: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Controls randomness in responses. Higher values like 0.8 make output more "
        "random, while lower values like 0.2 make it more focused and deterministic.",
    )
    top_p: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Controls cumulative probability of tokens to sample from. Higher "
        "values (0.95) keep more options, lower values (0.1) are more selective.",
    )
    top_k: Optional[int] = Field(
        None,
        description="Limits tokens to sample from at each step. Lower values (10) are "
        "more selective, higher values (100) allow more variety.",
    )
    max_tokens: Optional[int] = Field(
        None,
        description="Maximum tokens to generate. Model may generate fewer if response completes "
        "before reaching limit. None, and an omitted request field, do not leave the cap to "
        "the provider: the harness fills its own per-turn generation bound when the agent "
        "runs (the model's published output cap where that is smaller).",
    )
    stop: Optional[List[str]] = Field(
        None, description="List of strings that will stop generation when encountered."
    )
    frequency_penalty: Optional[float] = Field(
        None,
        description="Reduces repetition by lowering likelihood of repeated tokens. "
        "Range from -2.0 to 2.0.",
    )
    presence_penalty: Optional[float] = Field(
        None,
        description="Increases diversity by lowering likelihood of prompt tokens. "
        "Range from -2.0 to 2.0.",
    )
    seed: Optional[int] = Field(
        None, description="Random number seed for deterministic generation."
    )
    current_working_directory: Optional[str] = Field(
        ".",
        description="The current working directory for the agent.  Updated whenever the "
        "agent changes its working directory through code execution.  Defaults to '.'",
    )


class ModelSuggestionRequested(BaseModel):
    """The ``{hosting, model}`` pair a hub model suggestion asked for.

    Echoed inside :class:`ModelSuggestionNotice` so a caller can render what
    was declined without re-deriving it from the listing.
    """

    hosting: str = Field("", description="The suggested provider id.")
    model: str = Field("", description="The suggested model id.")


class ModelSuggestionNotice(BaseModel):
    """Why a hub model suggestion was not applied on THIS machine.

    Non-blocking by construction: the import this rides on already succeeded.
    The key is always present on an importing result -- ``None`` when nothing
    was suggested, or when the suggestion was available and consumed into the
    row's own ``hosting``/``model`` -- so a client can tell "nothing to say"
    from "this backend never reports suggestions", exactly like
    ``renamed_from`` (cross-repo contract §3.6). ``requested`` names the pair
    the hub carried; ``reason`` is the machine-side verdict (see
    ``local_operator.model.suggestion``).
    """

    reason: str = Field(
        ...,
        description=(
            "Why the suggestion was skipped: unknown_provider, provider_unavailable, "
            "local_not_configured, unknown_model, or invalid."
        ),
    )
    requested: ModelSuggestionRequested = Field(
        ..., description="The suggested pair this machine declined to apply."
    )


class ImportedAgent(Agent):
    """An agent this backend just WROTE from an archive or a hub pull.

    It adds the one field the caller cannot derive: the name the profile was
    renamed FROM when the registry already held the published one (cross-repo
    contract §3.6). Without it a pull of ``Coder`` over a local ``coder``
    returns a row called ``Coder (2)`` and nothing that explains why, so the
    user goes looking for an agent under the name they asked for.

    Declared as its own model rather than a field on :class:`Agent` because an
    ordinary agent row never carries it, and it is ``None`` rather than an
    absent key so a client can tell "nothing was renamed" from "this backend is
    too old to report renames". The response models of the two importing routes
    name this class, so FastAPI cannot silently drop the extra key the way it
    does when a route declares the narrower :class:`Agent`.
    """

    renamed_from: Optional[str] = Field(
        None,
        description="The published name the import was renamed FROM because the local "
        "registry already held it. None when the published name was free.",
    )
    model_notice: Optional[ModelSuggestionNotice] = Field(
        None,
        description="Non-blocking report for a hub model suggestion this machine could "
        "not honour; always present, null when nothing was suggested or it applied.",
    )


class AgentCreate(BaseModel):
    """Data required to create a new agent."""

    name: str = Field(..., description="Agent's name")
    #: See ``Agent.label``: default AND description, for the two different
    #: reasons documented there.
    label: Annotated[
        str | None,
        Field(
            description=(
                "The display label (free text, spaces allowed); 'name' remains the "
                "addressing key. Omitted (or '') derives from the name."
            )
        ),
    ] = None
    security_prompt: str | None = Field(
        None,
        description="The security prompt for the agent. Allows a user to explicitly "
        "specify the security context for the agent's code security checks.",
    )
    hosting: str | None = Field(
        None,
        description="The hosting environment for the agent. Defaults to 'openrouter'.",
    )
    model: str | None = Field(
        None,
        description="The model to use for the agent. Leave it unset to start on the "
        "hosting provider's SUGGESTED model, resolved from "
        "local_operator.model.defaults when neither an agent nor the config names "
        "one; a provider with no suggestion is an error rather than a guess.",
    )
    description: str | None = Field(
        None,
        description="A description of the agent. Defaults to ''.",
    )
    temperature: float | None = Field(
        None,
        description="Controls randomness in responses. Higher values like 0.8 make "
        "output more random, while lower values like 0.2 make it more focused and "
        "deterministic.",
    )
    top_p: float | None = Field(
        None,
        description="Controls cumulative probability of tokens to sample from. Higher "
        "values (0.95) keep more options, lower values (0.1) are more selective.",
    )
    top_k: int | None = Field(
        None,
        description="Limits tokens to sample from at each step. Lower values (10) are "
        "more selective, higher values (100) allow more variety.",
    )
    max_tokens: int | None = Field(
        None,
        ge=1,
        description="Maximum tokens to generate. Model may generate fewer if response completes "
        "before reaching limit. Omitted, the harness fills its own per-turn generation bound "
        "(the model's published output cap where that is smaller) rather than leaving the cap "
        "to the provider. Must be 1 or greater.",
    )
    stop: List[str] | None = Field(
        None,
        description="List of strings that will stop generation when encountered.",
    )
    frequency_penalty: float | None = Field(
        None,
        description="Reduces repetition by lowering likelihood of repeated tokens. "
        "Range from -2.0 to 2.0.",
    )
    presence_penalty: float | None = Field(
        None,
        description="Increases diversity by lowering likelihood of prompt tokens. "
        "Range from -2.0 to 2.0.",
    )
    seed: int | None = Field(
        None,
        description="Random number seed for deterministic generation.",
    )
    current_working_directory: str | None = Field(
        # default_factory so the LOCAL_OPERATOR_HOME override is honoured at
        # model-construction time rather than frozen to the literal home path at
        # import (see paths.default_agent_cwd).
        default_factory=default_agent_cwd,
        description="The current working directory for the agent.  Updated whenever the "
        "agent changes its working directory through code execution.  Defaults to "
        "'~/local-operator-home'.",
    )


class AgentUpdate(BaseModel):
    """Data for updating an existing agent."""

    #: Optional definition-CAS token from the agent detail this edit was based
    #: on. Absent/null is the documented legacy unconditional write; stale or
    #: malformed is refused 409 under the definition lock (``hub_sync.definition``).
    #: Declared in the ``Annotated`` form (like ``label`` below): as the FIRST
    #: field, the ``= Field(None, ...)`` form made pyright's synthesized init
    #: treat it as required, flagging every construction that omits it.
    expected_definition_revision: Annotated[
        str | None,
        Field(description="Opaque revision of the snapshot this edit was based on."),
    ] = None
    name: str | None = Field(None, description="Agent's name")
    #: See ``Agent.label``: default AND description, for the two different
    #: reasons documented there. Omit to leave the stored label alone; an empty
    #: string resets it to the derived default.
    label: Annotated[
        str | None,
        Field(
            description=(
                "The display label (free text, spaces allowed); 'name' remains the "
                "addressing key. Omit to leave it alone; '' resets to the derived default."
            )
        ),
    ] = None
    security_prompt: str | None = Field(
        None,
        description="The security prompt for the agent. Allows a user to explicitly "
        "specify the security context for the agent's code security checks.",
    )
    hosting: str | None = Field(
        None,
        description="The hosting environment for the agent. Defaults to 'openrouter'.",
    )
    model: str | None = Field(
        None,
        description="The model to use for the agent. Leave it unset to start on the "
        "hosting provider's SUGGESTED model, resolved from "
        "local_operator.model.defaults when neither an agent nor the config names "
        "one; a provider with no suggestion is an error rather than a guess.",
    )
    description: str | None = Field(
        None,
        description="A description of the agent.  Defaults to ''.",
    )
    tags: List[str] | None = Field(
        None,
        description="Tags for the agent.  Defaults to an empty list.",
    )
    categories: List[str] | None = Field(
        None,
        description="Categories for the agent.  Defaults to an empty list.",
    )
    temperature: float | None = Field(
        None,
        description="Controls randomness in responses. Higher values like 0.8 make output more "
        "random, while lower values like 0.2 make it more focused and deterministic.",
    )
    top_p: float | None = Field(
        None,
        description="Controls cumulative probability of tokens to sample from. Higher "
        "values (0.95) keep more options, lower values (0.1) are more selective.",
    )
    top_k: int | None = Field(
        None,
        description="Limits tokens to sample from at each step. Lower values (10) are more "
        "selective, higher values (100) allow more variety.",
    )
    max_tokens: int | None = Field(
        None,
        ge=1,
        description="Maximum tokens to generate. Model may generate fewer if response completes "
        "before reaching limit. Omitted, the harness fills its own per-turn generation bound "
        "(the model's published output cap where that is smaller) rather than leaving the cap "
        "to the provider. Must be 1 or greater.",
    )
    stop: List[str] | None = Field(
        None,
        description="List of strings that will stop generation when encountered.",
    )
    frequency_penalty: float | None = Field(
        None,
        description="Reduces repetition by lowering likelihood of repeated tokens. "
        "Range from -2.0 to 2.0.",
    )
    presence_penalty: float | None = Field(
        None,
        description="Increases diversity by lowering likelihood of prompt tokens. "
        "Range from -2.0 to 2.0.",
    )
    seed: int | None = Field(
        None,
        description="Random number seed for deterministic generation.",
    )
    current_working_directory: str | None = Field(
        None,
        description="The current working directory for the agent.  Updated whenever the "
        "agent changes its working directory through code execution.",
    )


class AgentListResult(BaseModel):
    """Paginated list result for agents."""

    total: int = Field(..., description="Total number of agents")
    page: int = Field(..., description="Current page number")
    per_page: int = Field(..., description="Number of agents per page")
    agents: List[Agent] = Field(..., description="List of agents")


class AgentGetConversationResult(BaseModel):
    """Schema for getting an agent conversation."""

    agent_id: str = Field(..., description="ID of the agent involved in the conversation")
    last_message_datetime: datetime = Field(
        ..., description="Date of the last message in the conversation"
    )
    first_message_datetime: datetime = Field(
        ..., description="Date of the first message in the conversation"
    )
    messages: List[ConversationRecord] = Field(
        default_factory=list, description="List of messages in the conversation"
    )
    page: int = Field(..., description="Current page number")
    per_page: int = Field(..., description="Number of messages per page")
    total: int = Field(..., description="Total number of messages in the conversation")
    count: int = Field(..., description="Number of messages in the current page")


class AgentExecutionHistoryResult(BaseModel):
    """Schema for getting an agent execution history."""

    agent_id: str = Field(..., description="ID of the agent involved in the execution history")
    history: List[CodeExecutionResult] = Field(..., description="List of code execution results")
    last_execution_datetime: datetime = Field(
        ..., description="Date of the last execution in the history"
    )
    first_execution_datetime: datetime = Field(
        ..., description="Date of the first execution in the history"
    )
    page: int = Field(..., description="Current page number")
    per_page: int = Field(..., description="Number of messages per page")
    total: int = Field(..., description="Total number of messages in the execution history")
    count: int = Field(..., description="Number of messages in the current page")


class JobResultSchema(BaseModel):
    """Schema for job result data.

    Attributes:
        id: Unique identifier for the job
        agent_id: Optional ID of the agent associated with the job
        status: Current status of the job
        prompt: The prompt that was submitted for processing
        model: The model used for processing
        hosting: The hosting service used
        created_at: Timestamp when the job was created
        started_at: Optional timestamp when the job processing started
        completed_at: Optional timestamp when the job completed
        result: Optional result data containing response, context, and stats
    """

    id: str = Field(..., description="Unique identifier for the job")
    agent_id: Optional[str] = Field(None, description="ID of the agent associated with the job")
    status: JobStatus = Field(..., description="Current status of the job")
    prompt: str = Field(..., description="The prompt that was submitted for processing")
    model: str = Field(..., description="The model used for processing")
    hosting: str = Field(..., description="The hosting service used")
    created_at: float = Field(..., description="Timestamp when the job was created")
    started_at: Optional[float] = Field(None, description="Timestamp when job processing started")
    completed_at: Optional[float] = Field(None, description="Timestamp when job completed")
    result: Optional[JobResult] = Field(
        None, description="Result data containing response, context, and stats"
    )


class AgentChatRequest(BaseModel):
    """Request body for chat generation endpoint.

    Attributes:
        hosting: Name of the hosting service to use for generation
        model: Name of the model to use for generation
        prompt: The prompt to generate a response for
        stream: Whether to stream the response token by token. Default: False
        options: Optional generation parameters to override defaults
        persist_conversation: Whether to persist the conversation history by
        continuously updating the agent's conversation history with each new message.
        Default: False
        user_message_id: Optional ID of the user message to assign to the first user message
            in the conversation.  This is used by the UI to prevent duplicate user
            messages after the initial render.
        attachments: Optional list of file paths (local or remote) to be used in the analysis.
            These files are expected to be publicly accessible.
    """

    hosting: str
    model: str
    prompt: str
    stream: bool = False
    options: Optional[ChatOptions] = None
    persist_conversation: bool = False
    user_message_id: Optional[str] = None
    attachments: Optional[List[str]] = None


class ConfigUpdate(BaseModel):
    """Data for updating configuration settings.

    Attributes:
        conversation_length: Number of conversation messages to retain
        detail_length: Maximum length of detailed conversation history
        max_learnings_history: Maximum number of learning entries to retain
        hosting: AI model hosting provider
        model_name: Name of the AI model to use
        auto_save_conversation: Whether to automatically save the conversation
    """

    conversation_length: Optional[int] = Field(
        None, description="Number of conversation messages to retain", ge=1
    )
    detail_length: Optional[int] = Field(
        None, description="Maximum length of detailed conversation history", ge=1
    )
    max_learnings_history: Optional[int] = Field(
        None, description="Maximum number of learning entries to retain", ge=1
    )
    hosting: Optional[str] = Field(None, description="AI model hosting provider")
    model_name: Optional[str] = Field(None, description="Name of the AI model to use")
    auto_save_conversation: Optional[bool] = Field(
        None, description="Whether to automatically save the conversation"
    )


class ConfigResponse(BaseModel):
    """Response containing configuration settings.

    Attributes:
        version: Configuration schema version for compatibility
        metadata: Metadata about the configuration
        values: Configuration settings
    """

    version: str = Field(..., description="Configuration schema version for compatibility")
    metadata: Dict[str, Any] = Field(..., description="Metadata about the configuration")
    values: Dict[str, Any] = Field(..., description="Configuration settings")


class SystemPromptResponse(BaseModel):
    """Response containing the system prompt content.

    Attributes:
        content: The content of the system prompt
        last_modified: Timestamp when the system prompt was last modified
    """

    content: str = Field(..., description="The content of the system prompt")
    last_modified: str = Field(
        ..., description="Timestamp when the system prompt was last modified"
    )


class SystemPromptUpdate(BaseModel):
    """Data for updating the system prompt.

    Attributes:
        content: The new content for the system prompt
    """

    content: str = Field(..., description="The new content for the system prompt")


class CredentialUpdate(BaseModel):
    """Data for updating a credential.

    Attributes:
        key: The credential key to update
        value: The new value for the credential
    """

    key: str = Field(..., description="The credential key to update")
    value: str = Field(..., description="The new value for the credential")


class CredentialKey(BaseModel):
    """Representation of a credential key.

    Attributes:
        key: The credential key name
    """

    key: str = Field(..., description="The credential key name")


class CredentialListResult(BaseModel):
    """Result containing a list of credential keys.

    Attributes:
        keys: List of credential keys
    """

    keys: List[str] = Field(..., description="List of credential keys")


class ModelEntry(BaseModel):
    """A single model entry.

    Attributes:
        id: Unique identifier for the model
        name: Optional display name for the model
        provider: The provider of the model
        info: Detailed information about the model
    """

    id: str = Field(..., description="Unique identifier for the model")
    name: Optional[str] = Field(None, description="Display name for the model")
    provider: str = Field(..., description="The provider of the model")
    info: ModelInfo = Field(..., description="Detailed information about the model")

    class Config:
        """Pydantic model configuration."""

        json_schema_extra = {
            "example": {
                "id": "claude-3-opus-20240229",
                "provider": "anthropic",
                "info": {
                    "input_price": 15000.0,
                    "output_price": 75000.0,
                    "max_tokens": 200000,
                    "context_window": 200000,
                    "supports_images": True,
                    "supports_prompt_cache": False,
                    "description": "Most powerful Claude model for highly complex tasks",
                },
            }
        }


class ModelListResponse(BaseModel):
    """Response for listing models.

    Attributes:
        models: List of model entries
    """

    models: List[ModelEntry] = Field(..., description="List of model entries")

    class Config:
        """Pydantic model configuration."""

        json_schema_extra = {
            "example": {
                "models": [
                    {
                        "id": "claude-3-opus-20240229",
                        "provider": "anthropic",
                        "info": {
                            "input_price": 15000.0,
                            "output_price": 75000.0,
                            "max_tokens": 200000,
                            "context_window": 200000,
                            "supports_images": True,
                            "supports_prompt_cache": False,
                            "description": "Most powerful Claude model for highly complex tasks",
                        },
                    },
                    {
                        "id": "gpt-4o",
                        "name": "GPT-4o",
                        "provider": "openai",
                        "info": {
                            "input_price": 5000.0,
                            "output_price": 15000.0,
                            "max_tokens": 128000,
                            "context_window": 128000,
                            "supports_images": True,
                            "supports_prompt_cache": False,
                            "description": "OpenAI's most advanced multimodal model",
                        },
                    },
                ]
            }
        }


class ProviderListResponse(BaseModel):
    """Response for listing providers.

    Attributes:
        providers: List of provider details
    """

    providers: List[ProviderDetail] = Field(..., description="List of provider details")

    class Config:
        """Pydantic model configuration."""

        json_schema_extra = {
            "example": {
                "providers": [
                    {
                        "id": "openai",
                        "name": "OpenAI",
                        "description": "OpenAI's API provides access to GPT-4o and other models",
                        "url": "https://platform.openai.com/",
                        "requiredCredentials": ["OPENAI_API_KEY"],
                    },
                    {
                        "id": "anthropic",
                        "name": "Anthropic",
                        "description": "Anthropic's Claude models for safe, helpful AI assistants",
                        "url": "https://www.anthropic.com/",
                        "requiredCredentials": ["ANTHROPIC_API_KEY"],
                    },
                ]
            }
        }


class ModelListQuerySort(str, Enum):
    """Sorting options for model listings."""

    ID = "id"
    NAME = "name"
    PROVIDER = "provider"
    RECOMMENDED = "recommended"


class ModelListQueryParams(BaseModel):
    """Query parameters for listing models.

    Attributes:
        provider: Optional provider to filter models by
        sort: Optional field to sort models by (default: 'id')
        direction: Optional sort direction ('ascending' or 'descending', default: 'ascending')
    """

    provider: Optional[str] = Field(None, description="Provider to filter models by")
    sort: Optional[ModelListQuerySort] = Field(
        ModelListQuerySort.RECOMMENDED, description="Field to sort models by"
    )
    direction: Optional[str] = Field(
        "ascending", description="Sort direction ('ascending' or 'descending')"
    )


class AgentImportResponse(BaseModel):
    """Response for agent import endpoint.

    Attributes:
        agent_id: ID of the imported agent
        name: Name of the imported agent
    """

    agent_id: str = Field(..., description="ID of the imported agent")
    name: str = Field(..., description="Name of the imported agent")


class HealthCheckResponse(BaseModel):
    """Response for health check endpoint.

    Attributes:
        version: Version of the Local Operator
        instance_id: Identity of the process answering (see below)
        pid: Process id of the server answering
        prefix: ``sys.prefix`` of the install that is serving
        install_kind: ``uv-tool`` / ``pipx`` / ``pip`` / ``editable`` / ``unknown``

    The last four are ADDITIVE, and every one of them is defaulted so this
    stays wire-compatible in both directions: an older client ignores fields it
    does not know, and an older server's response (which has none of them)
    still parses here. ``version`` keeps its spelling and meaning — it is what
    the update banner reads, and a client must not have to be rewritten to keep
    working.

    They exist because a 200 does not identify anything. Three daemons were
    live on one machine at once (``:1111``, ``:7341``, ``:8080``, three
    different builds), each answered ``/health``, and a dev server eleven
    releases behind was accepted as "the backend". ``instance_id`` is minted
    per process at startup and also written into the serve rendezvous record,
    so a discoverer can tell whether the process it reached is the process the
    record described; ``prefix``/``install_kind`` name WHICH install is
    serving, which is not the one on ``PATH``.
    """

    version: str = Field(..., description="Version of the Local Operator")
    instance_id: str = Field(
        default="",
        description=(
            "Identity of the process answering; minted at startup and carried in the "
            "serve rendezvous record, so a probe can confirm it reached the daemon it "
            "discovered. Empty on a server predating this field."
        ),
    )
    pid: int = Field(default=0, description="Process id of the server answering")
    prefix: str = Field(
        default="",
        description="sys.prefix of the install that is serving, i.e. WHICH install",
    )
    install_kind: str = Field(
        default="",
        description="How that install was made: uv-tool, pipx, pip, editable or unknown",
    )
    rolling_reload_contract: str = Field(
        default="",
        description="Positive daemon-owned request/scheduler continuity contract; empty is unknown",
    )
    # Additive and defaulted like the fields above. Mode only (enforcing /
    # skipped / disabled, plus the mechanism or skip reason) so `lop doctor`
    # and QA can read the posture without scraping logs; it discloses nothing
    # a same-user caller could not already read from the daemon's log.
    # ``None`` when the app is served without the gated protocol (test
    # clients, a bare uvicorn embed) or before the startup self-probe settles.
    peer_uid_check: Optional[dict[str, str]] = Field(
        default=None,
        description=(
            "Same-OS-user check on loopback connections: {mode, mechanism|reason}; "
            "null when not served by `lop serve` or not yet resolved"
        ),
    )
    # Positive capability advertisement: defaulted to False so parsing a payload
    # from a server predating Phase 18A fails closed rather than assuming
    # `lop update --target-version <VERSION>` is supported.
    update_target_version: bool = Field(
        default=False,
        description=(
            "Whether this install's `lop update` CLI supports pinning an exact "
            "PyPI release via `--target-version <VERSION>` (false when absent "
            "on older servers)"
        ),
    )


class WebsocketConnectionType(str, Enum):
    """Types of websocket connections."""

    MESSAGE = "message"
    HEALTH = "health"


# Schedule Schemas
class ScheduleResponse(BaseModel):
    """Response model for a schedule."""

    id: UUID
    agent_id: UUID
    prompt: str
    interval: int
    unit: ScheduleUnit
    is_active: bool
    one_time: bool
    created_at: datetime
    last_run_at: Optional[datetime] = None
    start_time_utc: Optional[datetime] = None
    end_time_utc: Optional[datetime] = None
    name: Optional[str] = None
    description: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "id": "a1b2c3d4-e5f6-7890-1234-567890abcdef",
                    "agent_id": "b2c3d4e5-f6a7-8901-2345-67890abcdef0",
                    "prompt": "Run daily report",
                    "interval": 1,
                    "unit": "DAYS",
                    "is_active": True,
                    "one_time": False,
                    "created_at": "2024-05-15T10:00:00Z",
                    "last_run_at": "2024-05-14T10:00:00Z",
                    "start_time_utc": "2024-01-01T00:00:00Z",
                    "end_time_utc": None,
                    "name": "Daily Report Generation",
                    "description": "Generates the daily sales report.",
                }
            ]
        }
    }


class ScheduleCreateRequest(BaseModel):
    """Request model for creating a new schedule."""

    prompt: str = Field(..., description="The prompt for the scheduled task.")
    interval: int = Field(
        ..., gt=0, description="The interval value for the schedule (e.g., 5 for every 5 minutes)."
    )
    unit: ScheduleUnit = Field(..., description="The unit for the interval (MINUTES, HOURS, DAYS).")
    is_active: bool = Field(True, description="Whether the schedule is active upon creation.")
    one_time: bool = Field(False, description="Whether this is a one-time schedule.")
    start_time_utc: Optional[datetime] = Field(
        None, description="Optional UTC start time for the schedule."
    )
    end_time_utc: Optional[datetime] = Field(
        None, description="Optional UTC end time for the schedule."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "Send weekly newsletter",
                    "interval": 1,
                    "unit": "DAYS",  # Assuming ScheduleUnit.DAYS, will be "DAYS" as string
                    "is_active": True,
                    "one_time": False,
                    "start_time_utc": "2024-06-01T09:00:00Z",
                    "name": "Weekly Newsletter",
                }
            ]
        }
    }


class ScheduleUpdateRequest(BaseModel):
    """Request model for updating an existing schedule. All fields are optional."""

    prompt: Optional[str] = Field(None, description="The prompt for the scheduled task.")
    interval: Optional[int] = Field(None, gt=0, description="The interval value for the schedule.")
    unit: Optional[ScheduleUnit] = Field(None, description="The unit for the interval.")
    is_active: Optional[bool] = Field(None, description="Whether the schedule is active.")
    one_time: Optional[bool] = Field(None, description="Whether this is a one-time schedule.")
    start_time_utc: Optional[datetime] = Field(
        None, description="Optional UTC start time for the schedule."
    )
    end_time_utc: Optional[datetime] = Field(
        None, description="Optional UTC end time for the schedule."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "prompt": "Run nightly backup",
                    "is_active": False,
                    "interval": 8,
                    "unit": "HOURS",
                }
            ]
        }
    }


class ScheduleListResponse(BaseModel):
    """Response model for a paginated list of schedules."""

    total: int = Field(..., description="Total number of schedules.")
    page: int = Field(..., description="Current page number.")
    per_page: int = Field(..., description="Number of schedules per page.")
    schedules: List[ScheduleResponse] = Field(
        ..., description="List of schedules for the current page."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "total": 100,
                    "page": 1,
                    "per_page": 10,
                    "schedules": [
                        {
                            "id": "a1b2c3d4-e5f6-7890-1234-567890abcdef",
                            "agent_id": "b2c3d4e5-f6a7-8901-2345-67890abcdef0",
                            "prompt": "Run daily report",
                            "interval": 1,
                            "unit": "DAYS",
                            "is_active": True,
                            "one_time": False,
                            "created_at": "2024-05-15T10:00:00Z",
                        }
                    ],
                }
            ]
        }
    }


class ExecutionVariable(BaseModel):
    """A single execution variable."""

    key: str = Field(..., description="The key of the execution variable.")
    value: str = Field(..., description="The value of the execution variable.")
    type: str = Field(..., description="The type of the execution variable.")


class ExecutionVariablesResponse(BaseModel):
    """Response model for a list of execution variables."""

    execution_variables: List[ExecutionVariable] = Field(
        ..., description="A list of execution variables."
    )


#: ISO 639-1 codes are exactly two lowercase ASCII letters; the hub validates
#: the same shape (``omitempty,len=2,lowercase``), so this is what keeps a code
#: the daemon accepts from being one the hub refuses downstream. The same shape
#: rides on the field itself as a JSON-schema ``pattern`` so a client generated
#: from the OpenAPI snapshot learns the constraint too (QA round 2, NIT 1).
_ISO_639_1_CODE = re.compile(r"\A[a-z]{2}\Z")


def _validate_language_code(value: Any) -> Any:
    """Validate an optional ISO 639-1 language code (two lowercase letters).

    Runs as a ``mode="before"`` field validator so the designed sentence below
    answers an invalid value before the field's schema-level pattern can reply
    with pydantic's generic "String should match pattern ..." -- without the
    ordering, the clear message the constraint exists for is lost.
    """
    if value is None or not isinstance(value, str):
        # None and non-strings are the core schema's questions; returning them
        # unchanged keeps its standard answers (the Optional null branch,
        # "Input should be a valid string") rather than pre-empting them.
        return value
    if not _ISO_639_1_CODE.match(value):
        raise ValueError(
            'language_code must be a two-letter ISO 639-1 code in lowercase (e.g. "en").'
        )
    return value


#: The cap on text a speech request may carry. It equals the HUB's own cap
#: (``docs/SPEECH.md``: input is capped at 10,000 characters), so the daemon
#: refuses at the same boundary instead of forwarding a body the hub will reject.
#: On the agent route it is also the only bound on what one call can cost: the
#: request carries no agent identity, so a standalone daemon's admitted origins
#: can make it synthesize at most this much of the operator's own vendor key
#: (voicing S2 security round 1, S-1). The direct ``/v1/tools/speech`` route is a
#: pure hub pass-through and is deliberately NOT capped here: the hub owns that
#: refusal and its own error shape.
MAX_SPEECH_INPUT_CHARS = 10_000


class SpeechRequest(BaseModel):
    """Request body for speech generation endpoint.

    Attributes:
        input: The text to generate speech from.
        instructions: Additional prompt with instructions for the speech generation.
        model: The model to use for generation. OMITTED together with ``voice``
            selects the descriptor-driven shape: the daemon derives the voice
            from ``speech.voice.*`` and sends a ``voice_descriptor``, which is
            what the desktop UI's agent-less fallback posts.
        voice: The voice to use for generation. See ``model``.
        response_format: The format of the audio response. Default: "mp3".
        speed: The speed of the speech. Default: 1.0.
        provider: The provider to use for generation. Default: "openai".
        language_code: Optional ISO 639-1 language code for the synthesis.
    """

    input: str = Field(..., description="The text to generate speech from.")
    instructions: Optional[str] = Field(
        None, description="Additional prompt with instructions for the speech generation."
    )
    # Optional as a PAIR: both absent is the descriptor-driven request, and no
    # client could produce that state while they were required, so making them
    # optional is additive. One of the two without the other is still a legacy
    # request and is forwarded as such.
    model: Optional[str] = Field(None, description="The model to use for generation.")
    voice: Optional[str] = Field(None, description="The voice to use for generation.")
    response_format: str = Field(
        "mp3", description='The format of the audio response. Default: "mp3".'
    )
    speed: float = Field(1.0, description="The speed of the speech. Default: 1.0.")
    provider: str = Field(
        "openai", description='The provider to use for generation. Default: "openai".'
    )
    language_code: Optional[str] = Field(
        None,
        pattern=r"^[a-z]{2}$",
        description=(
            'Optional ISO 639-1 language code (e.g. "es") for the speech synthesis. '
            "Omitted when unset so the provider can auto-detect."
        ),
    )
    session_id: Optional[str] = Field(
        None,
        description=(
            "Optional conversation id this synthesis belongs to (PR-3). Additive "
            "and tolerant: a daemon that predates the field ignores it, a current "
            "one records the call's cost against the session (analytics, and the "
            "pending marker the session's published spend can state). Omitted "
            "when unset — the call is then recorded with no session, never "
            "guessed onto one."
        ),
    )

    @field_validator("language_code", mode="before")
    @classmethod
    def _check_language_code(cls, value: Any) -> Any:
        return _validate_language_code(value)


class AgentSpeechRequest(BaseModel):
    """Request body for agent-based speech generation endpoint.

    Attributes:
        input_text: The text to generate speech from.
        response_format: The format of the audio response. Default: "mp3".
        language_code: Optional ISO 639-1 language code for the synthesis.
    """

    input_text: str = Field(
        ...,
        max_length=MAX_SPEECH_INPUT_CHARS,
        description="The text to generate speech from.",
    )
    response_format: str = Field(
        "mp3", description='The format of the audio response. Default: "mp3".'
    )
    language_code: Optional[str] = Field(
        None,
        pattern=r"^[a-z]{2}$",
        description=(
            'Optional ISO 639-1 language code (e.g. "es") for the speech synthesis. '
            "Omitted when unset so the provider can auto-detect."
        ),
    )

    @field_validator("language_code", mode="before")
    @classmethod
    def _check_language_code(cls, value: Any) -> Any:
        return _validate_language_code(value)


class AgentEditFileRequest(BaseModel):
    """Request body for agent edit endpoint.

    Attributes:
        hosting: The hosting service to use for the edit.
        model: The model to use for the edit.
        file_path: The workspace path, or display identity when content is supplied.
        file_content: Optional live editor buffer; an empty string is a valid buffer.
        edit_prompt: The prompt for the edit.
        selection: The selection to edit.
        attachments: The attachments to use for the edit.
    """

    hosting: str = Field(..., description="The hosting service to use for the edit.")
    model: str = Field(..., description="The model to use for the edit.")
    file_path: str = Field(
        ...,
        description="Workspace file path, or display identity when file_content is supplied.",
    )
    file_content: Optional[str] = Field(
        None,
        description=(
            "Live editor buffer. When supplied (including an empty string), the server does "
            "not read file_path. When omitted or null, reads are confined to the agent workspace."
        ),
    )
    selection: Optional[str] = Field(None, description="The selection to edit.")
    edit_prompt: str = Field(..., description="The prompt for the edit.")
    attachments: Optional[List[str]] = Field(
        None, description="The attachments to use for the edit."
    )


class AgentEditFileResponse(BaseModel):
    """Response from agent edit endpoint.

    Attributes:
        file_path: The path to the file that was edited.
        raw_response: The raw response from the model.
        edit_prompt: The prompt for the edit.
        edit_diffs: The generated edit diffs.
    """

    file_path: str = Field(..., description="The path to the file that was edited.")
    raw_response: str = Field(..., description="The raw response from the model.")
    edit_prompt: str = Field(..., description="The prompt for the edit.")
    edit_diffs: List[Dict[str, str]] = Field(
        ..., description="The generated edit diffs with dicts with find and replace keys."
    )
