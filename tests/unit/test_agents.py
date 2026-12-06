import io
import json
import os
import shutil
import ssl
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dill
import pytest
import requests
import yaml
from pydantic import ValidationError

from local_operator.agents import AgentEditFields, AgentRegistry, agents_store_present
from local_operator.clients.tavily import TavilyResponse, TavilyResult
from local_operator.harness.types import ChatRequest, Message, ModelSpec
from local_operator.types import (
    AgentState,
    CodeExecutionResult,
    ConversationRecord,
    ConversationRole,
    ExecutionType,
    ProcessResponseStatus,
)


@pytest.fixture
def temp_agents_dir(tmp_path: Path) -> Path:
    dir_path = tmp_path / "agents_test"
    dir_path.mkdir()
    return dir_path


def test_create_agent_success(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Test Agent"
    edit_metadata = AgentEditFields(
        name=agent_name,
        security_prompt="test security prompt",
        hosting="test-hosting",
        model="test-model",
        description="test description",
        last_message="test last message",
        tags=["test-tag1", "test-tag2"],
        categories=["test-category1", "test-category2"],
        temperature=0.7,
        top_p=1.0,
        top_k=20,
        max_tokens=2048,
        stop=["stop"],
        frequency_penalty=0.12,
        presence_penalty=0.34,
        seed=42,
        current_working_directory="/tmp/path",
    )
    agent = registry.create_agent(edit_metadata)
    agents = registry.list_agents()
    assert len(agents) == 1
    created_agent = agents[0]
    assert created_agent.name == agent_name
    assert created_agent.id == agent.id
    assert created_agent.security_prompt == "test security prompt"
    assert created_agent.hosting == "test-hosting"
    assert created_agent.model == "test-model"
    assert created_agent.description == "test description"
    assert created_agent.last_message == "test last message"
    assert created_agent.tags == ["test-tag1", "test-tag2"]
    assert created_agent.categories == ["test-category1", "test-category2"]
    assert created_agent.last_message_datetime is not None
    assert created_agent.temperature == 0.7
    assert created_agent.top_p == 1.0
    assert created_agent.top_k == 20
    assert created_agent.max_tokens == 2048
    assert created_agent.stop == ["stop"]
    assert created_agent.frequency_penalty == 0.12
    assert created_agent.presence_penalty == 0.34
    assert created_agent.seed == 42
    assert created_agent.current_working_directory == "/tmp/path"

    # Verify that the agent directory is created
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent.id
    assert agent_dir.exists()

    # Verify that agent.yml file is created
    agent_yml_file = agent_dir / "agent.yml"
    assert agent_yml_file.exists()

    # Verify that the conversation files are created
    conversation_file = agent_dir / "conversation.jsonl"
    assert conversation_file.exists()
    execution_history_file = agent_dir / "execution_history.jsonl"
    assert execution_history_file.exists()
    learnings_file = agent_dir / "learnings.jsonl"
    assert learnings_file.exists()


def test_create_agent_duplicate(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Duplicate Agent"
    edit_metadata = AgentEditFields(
        name=agent_name,
        security_prompt="test security prompt",
        hosting="test-hosting",
        model="test-model",
        description="",
        last_message="",
        tags=["test-tag1", "test-tag2"],
        categories=["test-category1", "test-category2"],
        temperature=0.7,
        top_p=1.0,
        top_k=None,
        max_tokens=2048,
        stop=None,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        seed=None,
        current_working_directory="/tmp/path",
    )
    registry.create_agent(edit_metadata)
    with pytest.raises(ValueError) as exc_info:
        # Attempt to create another agent with the same name
        registry.create_agent(
            AgentEditFields(
                name=agent_name,
                security_prompt="",
                hosting="",
                model="",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            )
        )
    assert f"Agent with name {agent_name} already exists" in str(exc_info.value)


@pytest.mark.parametrize(
    "test_case",
    [
        {
            "name": "name_only",
            "original": AgentEditFields(
                name="Original Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name="Updated Agent",
                security_prompt=None,
                hosting=None,
                model=None,
                description=None,
                last_message=None,
                tags=None,
                categories=None,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=None,
                stop=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                current_working_directory=None,
            ),
            "expected_name": "Updated Agent",
            "expected_prompt": "original prompt",
            "expected_hosting": "test-hosting",
            "expected_model": "test-model",
        },
        {
            "name": "security_only",
            "original": AgentEditFields(
                name="Test Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name=None,
                security_prompt="New security prompt",
                hosting=None,
                model=None,
                description=None,
                last_message=None,
                tags=None,
                categories=None,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=None,
                stop=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                current_working_directory=None,
            ),
            "expected_name": "Test Agent",
            "expected_prompt": "New security prompt",
            "expected_hosting": "test-hosting",
            "expected_model": "test-model",
        },
        {
            "name": "hosting_only",
            "original": AgentEditFields(
                name="Test Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                temperature=0.7,
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name=None,
                security_prompt=None,
                hosting="new-hosting",
                model=None,
                description=None,
                tags=None,
                categories=None,
                last_message=None,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=None,
                stop=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                current_working_directory=None,
            ),
            "expected_name": "Test Agent",
            "expected_prompt": "original prompt",
            "expected_hosting": "new-hosting",
            "expected_model": "test-model",
        },
        {
            "name": "model_only",
            "original": AgentEditFields(
                name="Test Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name=None,
                security_prompt=None,
                hosting=None,
                model="new-model",
                description=None,
                last_message=None,
                tags=None,
                categories=None,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=None,
                stop=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                current_working_directory=None,
            ),
            "expected_name": "Test Agent",
            "expected_prompt": "original prompt",
            "expected_hosting": "test-hosting",
            "expected_model": "new-model",
        },
        {
            "name": "all_fields",
            "original": AgentEditFields(
                name="Original Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name="Updated Agent",
                security_prompt="New security prompt",
                hosting="new-hosting",
                model="new-model",
                description="new description",
                last_message="new message",
                tags=["test-tag3", "test-tag4"],
                categories=["test-category3", "test-category4"],
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                max_tokens=1024,
                stop=["stop"],
                frequency_penalty=0.1,
                presence_penalty=0.2,
                seed=42,
                current_working_directory=None,
            ),
            "expected_name": "Updated Agent",
            "expected_prompt": "New security prompt",
            "expected_hosting": "new-hosting",
            "expected_model": "new-model",
        },
        {
            "name": "no_fields",
            "original": AgentEditFields(
                name="Test Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name=None,
                security_prompt=None,
                hosting=None,
                model=None,
                description=None,
                last_message=None,
                tags=None,
                categories=None,
                temperature=None,
                top_p=None,
                top_k=None,
                max_tokens=None,
                stop=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                current_working_directory=None,
            ),
            "expected_name": "Test Agent",
            "expected_prompt": "original prompt",
            "expected_hosting": "test-hosting",
            "expected_model": "test-model",
        },
        {
            "name": "empty_strings",
            "original": AgentEditFields(
                name="Test Agent",
                security_prompt="original prompt",
                hosting="test-hosting",
                model="test-model",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
            "update": AgentEditFields(
                name="",
                security_prompt="",
                hosting="",
                model="",
                description="",
                last_message="",
                tags=None,
                categories=None,
                temperature=0.0,
                top_p=0.0,
                top_k=0,
                # ``0`` is rejected at this ingress now (review R2-m2): it was
                # never "unlimited", it was "nobody asked" read as the model's
                # published capability by the wire clamp. ``None`` is that value.
                max_tokens=None,
                stop=[],
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=0,
                current_working_directory=None,
            ),
            "expected_name": "",
            "expected_prompt": "",
            "expected_hosting": "",
            "expected_model": "",
        },
    ],
)
def test_update_agent(temp_agents_dir: Path, test_case):
    registry = AgentRegistry(temp_agents_dir)

    # Create initial agent
    agent = registry.create_agent(test_case["original"])

    # Edit the agent
    registry.update_agent(agent.id, test_case["update"])

    # Verify updates
    updated_agent = registry.get_agent(agent.id)
    assert updated_agent.name == test_case["expected_name"]
    assert updated_agent.security_prompt == test_case["expected_prompt"]


def test_delete_agent(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Agent to Delete"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Ensure agent directory exists before deletion
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent.id
    assert agent_dir.exists()

    # Delete the agent and verify it is removed from the registry
    registry.delete_agent(agent.id)
    with pytest.raises(KeyError):
        registry.get_agent(agent.id)

    # Verify that the agent directory has been deleted
    assert not agent_dir.exists()


def test_get_agent_not_found(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    with pytest.raises(KeyError) as exc_info:
        registry.get_agent("non-existent-id")
    assert "Agent with id non-existent-id not found" in str(exc_info.value)


def test_list_agents(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    # Initially, the agents list should be empty
    assert registry.list_agents() == []

    # Create two agents and verify the list
    agent1 = registry.create_agent(
        AgentEditFields(
            name="Agent One",
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )
    agent2 = registry.create_agent(
        AgentEditFields(
            name="Agent Two",
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )
    agents = registry.list_agents()
    assert len(agents) == 2
    names = {agent.name for agent in agents}
    assert names == {"Agent One", "Agent Two"}
    ids = {agent.id for agent in agents}
    assert ids == {agent1.id, agent2.id}


def test_save_and_load_state(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Agent State"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    timestamp = datetime.now()

    conversation = [
        ConversationRecord(role=ConversationRole.USER, content="Hello", timestamp=timestamp),
        ConversationRecord(
            role=ConversationRole.ASSISTANT, content="Hi there!", timestamp=timestamp
        ),
    ]
    execution_history = [
        CodeExecutionResult(
            stdout="",
            stderr="",
            logging="",
            message="This is a test code execution result",
            code="print('Hello, world!')",
            formatted_print="Hello, world!",
            role=ConversationRole.ASSISTANT,
            status=ProcessResponseStatus.SUCCESS,
            files=[],
            timestamp=timestamp,
        )
    ]
    learnings = ["Test learning 1", "Test learning 2"]
    current_plan = "Test current plan"
    instruction_details = "Test instruction details"

    # Save the conversation with all data
    registry.save_agent_state(
        agent_id=agent.id,
        agent_state=AgentState(
            version="",
            conversation=conversation,
            execution_history=execution_history,
            learnings=learnings,
            current_plan=current_plan,
            instruction_details=instruction_details,
            agent_system_prompt="test system prompt",
        ),
    )

    # Verify JSONL files exist
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent.id

    conversation_file = agent_dir / "conversation.jsonl"
    assert conversation_file.exists()
    assert conversation_file.stat().st_size > 0

    execution_history_file = agent_dir / "execution_history.jsonl"
    assert execution_history_file.exists()
    assert execution_history_file.stat().st_size > 0

    learnings_file = agent_dir / "learnings.jsonl"
    assert learnings_file.exists()
    assert learnings_file.stat().st_size > 0

    plan_file = agent_dir / "current_plan.txt"
    assert plan_file.exists()
    with plan_file.open("r") as f:
        assert f.read() == current_plan

    instruction_file = agent_dir / "instruction_details.txt"
    assert instruction_file.exists()
    with instruction_file.open("r") as f:
        assert f.read() == instruction_details

    system_prompt_file = agent_dir / "system_prompt.md"
    assert system_prompt_file.exists()
    with system_prompt_file.open("r") as f:
        assert f.read() == "test system prompt"

    # Load the conversation and verify data
    loaded_conversation_data = registry.load_agent_state(agent.id)
    assert loaded_conversation_data.conversation == conversation
    assert loaded_conversation_data.execution_history == execution_history
    assert loaded_conversation_data.learnings == learnings
    assert loaded_conversation_data.current_plan == current_plan
    assert loaded_conversation_data.instruction_details == instruction_details


def test_load_nonexistent_conversation(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent = registry.create_agent(
        AgentEditFields(
            name="Agent No Conversation",
            security_prompt=None,
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Get agent directory
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent.id

    # Remove the conversation files to simulate missing files
    conversation_file = agent_dir / "conversation.jsonl"
    if conversation_file.exists():
        conversation_file.unlink()

    execution_history_file = agent_dir / "execution_history.jsonl"
    if execution_history_file.exists():
        execution_history_file.unlink()

    learnings_file = agent_dir / "learnings.jsonl"
    if learnings_file.exists():
        learnings_file.unlink()

    # Also remove old format file for backward compatibility
    old_conversation_file = temp_agents_dir / f"{agent.id}_conversation.json"
    if old_conversation_file.exists():
        old_conversation_file.unlink()

    # Load conversation and verify it's empty
    conversation_data = registry.load_agent_state(agent.id)
    assert conversation_data.conversation == []
    assert conversation_data.execution_history == []
    assert conversation_data.learnings == []
    assert conversation_data.current_plan is None
    assert conversation_data.instruction_details is None


def test_update_agent_not_found(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    with pytest.raises(KeyError):
        registry.update_agent(
            "non-existent-id",
            AgentEditFields(
                name="New Name",
                security_prompt=None,
                hosting="",
                model="",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            ),
        )


def test_delete_agent_not_found(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    with pytest.raises(KeyError):
        registry.delete_agent("non-existent-id")


def test_create_agent_save_failure(temp_agents_dir: Path, monkeypatch):
    registry = AgentRegistry(temp_agents_dir)

    # Create a test agent directory path
    agent_dir = registry.agents_dir / "test-agent-id"
    if not agent_dir.exists():
        agent_dir.mkdir(parents=True, exist_ok=True)

    # Monkey-patch the open method on the Path type to simulate a write failure
    def fake_open(*args, **kwargs):
        raise Exception("Fake write failure")

    # Patch the open method for agent.yml
    agent_yml_path = agent_dir / "agent.yml"
    monkeypatch.setattr(type(agent_yml_path), "open", fake_open)

    # Mock uuid.uuid4 to return a predictable ID
    def mock_uuid4():
        return "test-agent-id"

    monkeypatch.setattr(uuid, "uuid4", mock_uuid4)

    with pytest.raises(Exception) as exc_info:
        registry.create_agent(
            AgentEditFields(
                name="Agent Fail",
                security_prompt=None,
                hosting="",
                model="",
                description="",
                last_message="",
                tags=["test-tag1", "test-tag2"],
                categories=["test-category1", "test-category2"],
                temperature=0.7,
                top_p=1.0,
                top_k=None,
                max_tokens=2048,
                stop=None,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                seed=None,
                current_working_directory=None,
            )
        )
    assert str(exc_info.value) == "Fake write failure"


def test_clone_agent(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    source_name = "Source Agent"
    source_agent = registry.create_agent(
        AgentEditFields(
            name=source_name,
            security_prompt="test security prompt",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Add some conversation history to source agent
    conversation = [
        ConversationRecord(role=ConversationRole.USER, content="Hello"),
        ConversationRecord(role=ConversationRole.ASSISTANT, content="Hi there!"),
    ]
    execution_history = [
        CodeExecutionResult(
            stdout="",
            stderr="",
            logging="",
            message="This is a test code execution result",
            code="print('Hello, world!')",
            formatted_print="Hello, world!",
            role=ConversationRole.ASSISTANT,
            status=ProcessResponseStatus.SUCCESS,
            files=[],
        )
    ]
    learnings = ["Test learning 1", "Test learning 2"]
    current_plan = "Test current plan"
    instruction_details = "Test instruction details"

    # Save the conversation with all data
    registry.save_agent_state(
        agent_id=source_agent.id,
        agent_state=AgentState(
            version="",
            conversation=conversation,
            execution_history=execution_history,
            learnings=learnings,
            current_plan=current_plan,
            instruction_details=instruction_details,
            agent_system_prompt="test system prompt",
        ),
    )

    # Clone the agent
    cloned_agent = registry.clone_agent(source_agent.id, "Cloned Agent")
    assert cloned_agent.name == "Cloned Agent"
    assert cloned_agent.id != source_agent.id
    assert cloned_agent.security_prompt == "test security prompt"

    # Verify agent directory was created
    agents_dir = temp_agents_dir / "agents"
    cloned_agent_dir = agents_dir / cloned_agent.id
    assert cloned_agent_dir.exists()

    # Verify agent.yml file was created
    agent_yml_file = cloned_agent_dir / "agent.yml"
    assert agent_yml_file.exists()

    # Verify conversation files were created
    conversation_file = cloned_agent_dir / "conversation.jsonl"
    assert conversation_file.exists()
    execution_history_file = cloned_agent_dir / "execution_history.jsonl"
    assert execution_history_file.exists()
    learnings_file = cloned_agent_dir / "learnings.jsonl"
    assert learnings_file.exists()

    # Verify plan and instruction files were created
    plan_file = cloned_agent_dir / "current_plan.txt"
    assert plan_file.exists()
    instruction_file = cloned_agent_dir / "instruction_details.txt"
    assert instruction_file.exists()

    # Verify system prompt file was created
    system_prompt_file = cloned_agent_dir / "system_prompt.md"
    assert system_prompt_file.exists()
    with system_prompt_file.open("r") as f:
        assert f.read() == "test system prompt"

    # Verify conversation was copied
    cloned_conversation_data = registry.load_agent_state(cloned_agent.id)
    assert cloned_conversation_data.conversation == conversation
    assert cloned_conversation_data.execution_history == execution_history
    assert cloned_conversation_data.learnings == learnings
    assert cloned_conversation_data.current_plan == current_plan
    assert cloned_conversation_data.instruction_details == instruction_details


def test_clone_agent_not_found(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    with pytest.raises(KeyError):
        registry.clone_agent("non-existent-id", "New Clone")


def test_clone_agent_duplicate_name(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    source_agent = registry.create_agent(
        AgentEditFields(
            name="Source",
            security_prompt=None,
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )
    registry.create_agent(
        AgentEditFields(
            name="Existing",
            security_prompt=None,
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    with pytest.raises(ValueError):
        registry.clone_agent(source_agent.id, "Existing")


def test_get_agent_by_name(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)

    # Create a test agent
    agent_name = "Test Agent"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="test security prompt",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Test finding existing agent
    found_agent = registry.get_agent_by_name(agent_name)
    assert found_agent is not None
    assert found_agent.id == agent.id
    assert found_agent.name == agent_name
    assert found_agent.security_prompt == "test security prompt"

    # Test finding non-existent agent
    not_found = registry.get_agent_by_name("Non Existent")
    assert not_found is None


def test_create_autosave_agent(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)

    # Create the autosave agent
    autosave_agent = registry.create_autosave_agent()

    # Assert that the agent was created with the correct ID and name
    assert autosave_agent.id == "autosave"
    assert autosave_agent.name == "autosave"

    # Assert that the agent is now in the registry
    retrieved_agent = registry.get_agent("autosave")
    assert retrieved_agent == autosave_agent

    # Call create_autosave_agent again, should return the existing agent
    existing_autosave_agent = registry.create_autosave_agent()
    assert existing_autosave_agent == autosave_agent


def test_get_autosave_agent(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)

    # Create the autosave agent
    autosave_agent = registry.create_autosave_agent()

    # Retrieve the autosave agent
    retrieved_agent = registry.get_autosave_agent()

    # Assert that the retrieved agent is the same as the created agent
    assert retrieved_agent == autosave_agent


def test_get_autosave_agent_not_found(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)

    # If the autosave agent doesn't exist, create it
    with pytest.raises(KeyError):
        registry.get_autosave_agent()


def test_save_and_load_agent_context(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Agent Context Test"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Define a class with a member function for testing
    class TestClass:
        def __init__(self, value: int):
            self.value = value

        def multiply(self, factor: int) -> int:
            return self.value * factor

    # Define a non-lambda function for testing
    def multiply(a: int, b: int) -> int:
        return a * b

    # Define a generator function for testing
    def count_generator(max_value: int):
        count = 0
        while count < max_value:
            yield count
            count += 1

    # Test SSL context
    ssl_context = ssl.create_default_context()

    # Create a test context
    test_context = {
        "variables": {"x": 10, "y": 20, "result": 30},
        "functions": {"add": lambda a, b: a + b, "multiply": multiply},
        "add": lambda a, b: a + b,
        "multiply": multiply,
        "objects": {"data": {"name": "test", "value": 42}},
        "class_instance": TestClass(5),
        "generator": count_generator(5),
        "ssl_context": ssl_context,
        "tools": {"should_not_be_saved": True},  # This should be excluded at top level
        "nested": {"tools": {"should_be_saved": True}},  # This should be saved (nested)
        "os": os,
        "requests": requests,
        "builtin_enumerate": enumerate,
        "builtin_range": range,
        "builtin_zip": zip,
        "empty_value": None,
    }

    # Save the context
    registry.save_agent_context(agent.id, test_context)

    # Verify context files exist
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent.id
    new_context_file = agent_dir / "context.pkl"
    assert new_context_file.exists()

    # Load the context
    loaded_context = registry.load_agent_context(agent.id)

    # Verify the loaded context matches the original
    assert loaded_context["variables"]["x"] == test_context["variables"]["x"]
    assert loaded_context["variables"]["y"] == test_context["variables"]["y"]
    assert loaded_context["variables"]["result"] == test_context["variables"]["result"]
    assert loaded_context["objects"]["data"]["name"] == test_context["objects"]["data"]["name"]
    assert loaded_context["objects"]["data"]["value"] == test_context["objects"]["data"]["value"]
    # Verify both lambda and non-lambda functions work
    assert loaded_context["functions"]["add"](5, 7) == 12
    assert loaded_context["functions"]["multiply"](5, 7) == 35
    assert loaded_context["add"](5, 7) == 12
    assert loaded_context["multiply"](5, 7) == 35
    # Verify class instance and its method work
    assert loaded_context["class_instance"].value == 5
    assert loaded_context["class_instance"].multiply(3) == 15
    # Verify generator was converted to list
    assert isinstance(loaded_context["generator"], list)
    assert loaded_context["generator"] == [0, 1, 2, 3, 4]

    assert "ssl_context" not in loaded_context
    assert "builtin_enumerate" not in loaded_context
    assert "builtin_range" not in loaded_context
    assert "builtin_zip" not in loaded_context
    assert "empty_value" not in loaded_context

    # Verify top-level "tools" key is not saved
    assert "tools" not in loaded_context

    # Verify "os" and "requests" are saved
    assert loaded_context["os"] == os
    assert loaded_context["requests"] == requests

    # Verify nested "tools" objects are saved
    assert loaded_context["nested"]["tools"]["should_be_saved"] is True


def test_load_nonexistent_agent_context(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent = registry.create_agent(
        AgentEditFields(
            name="Agent No Context",
            security_prompt=None,
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Load context for an agent that doesn't have one
    context = registry.load_agent_context(agent.id)
    assert context is None


def test_update_agent_state_with_context(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Agent State Context Test"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="",
            hosting="",
            model="",
            description="",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Create test data
    conversation = [
        ConversationRecord(role=ConversationRole.USER, content="Hello", should_summarize=True),
        ConversationRecord(
            role=ConversationRole.ASSISTANT, content="Hi there!", should_summarize=True
        ),
    ]
    code_history = [
        CodeExecutionResult(
            role=ConversationRole.ASSISTANT,
            message="Test execution",
            code="print('test')",
            stdout="test",
            stderr="",
            logging="",
            formatted_print="",
            status=ProcessResponseStatus.SUCCESS,
            files=[],
        )
    ]
    test_context = {"variables": {"x": 1, "y": 2}, "functions": {"add": lambda a, b: a + b}}
    test_working_dir = "/test/path"

    # Update agent state
    registry.update_agent_state(
        agent_id=agent.id,
        agent_state=AgentState(
            version="",
            conversation=conversation,
            execution_history=code_history,
            learnings=[],
            current_plan="",
            instruction_details="",
            agent_system_prompt="",
        ),
        context=test_context,
        current_working_directory=test_working_dir,
    )

    # Verify conversation was saved
    saved_conversation = registry.get_agent_conversation_history(agent.id)
    assert len(saved_conversation) == 3
    assert saved_conversation[0].role == ConversationRole.USER
    assert saved_conversation[0].content == "Hello"
    assert saved_conversation[1].role == ConversationRole.ASSISTANT
    assert saved_conversation[1].content == "Hi there!"
    assert saved_conversation[2].role == ConversationRole.USER
    assert "test/path" in saved_conversation[2].content

    # Verify code history was saved
    saved_code_history = registry.get_agent_execution_history(agent.id)
    assert len(saved_code_history) == 2
    assert saved_code_history[0].message == "Test execution"
    assert saved_code_history[0].code == "print('test')"
    assert "test/path" in saved_code_history[1].message
    assert saved_code_history[1].execution_type is ExecutionType.INFO

    # Verify context was saved
    loaded_context = registry.load_agent_context(agent.id)
    assert loaded_context["variables"]["x"] == 1
    assert loaded_context["variables"]["y"] == 2
    assert loaded_context["functions"]["add"](1, 2) == 3

    # Verify working directory was updated
    updated_agent = registry.get_agent(agent.id)
    assert updated_agent.current_working_directory == test_working_dir


def test_update_agent_unpickleable_context(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Test Agent"
    edit_metadata = AgentEditFields(
        name=agent_name,
        security_prompt="test security prompt",
        hosting="test-hosting",
        model="test-model",
        description="",
        last_message="",
        tags=["test-tag1", "test-tag2"],
        categories=["test-category1", "test-category2"],
        temperature=0.7,
        top_p=1.0,
        top_k=None,
        max_tokens=2048,
        stop=None,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        seed=None,
        current_working_directory=None,
    )
    agent = registry.create_agent(edit_metadata)

    # Create test context with unpickleable object
    unpickleable_context = {
        "variables": {"x": 10, "y": 20},
        "ssl_context": ssl.create_default_context(),
        "pydantic_model": TavilyResponse(
            query="test query",
            results=[
                TavilyResult(
                    title="Test Title",
                    url="https://test.com",
                    content="Test Content",
                    score=0.95,
                )
            ],
        ),
    }

    # Save the context
    registry.save_agent_context(agent.id, unpickleable_context)

    # Load and verify the context
    loaded_context = registry.load_agent_context(agent.id)

    # Verify the pickleable parts were saved
    assert loaded_context["variables"]["x"] == 10
    assert loaded_context["variables"]["y"] == 20
    assert loaded_context["pydantic_model"].query == "test query"

    # Verify unpickleable object was converted to string
    assert "ssl_context" not in loaded_context

    # Verify the pydantic model was saved
    assert len(loaded_context["pydantic_model"].results) == 1
    assert loaded_context["pydantic_model"].results[0].title == "Test Title"
    assert loaded_context["pydantic_model"].results[0].url == "https://test.com"
    assert loaded_context["pydantic_model"].results[0].content == "Test Content"
    assert loaded_context["pydantic_model"].results[0].score == 0.95


def test_migrate_legacy_agents(temp_agents_dir: Path):
    """Test migration of agents from old format to new format."""
    # Since legacy migration has been removed, we'll create an agent directly in the new format
    # to verify the basic functionality still works

    agent_id = "test-agent-1"
    agent_name = "Test Agent 1"

    # Create agent directory
    agents_dir = temp_agents_dir / "agents"
    agent_dir = agents_dir / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)

    # Create agent.yml file
    agent_data = {
        "id": agent_id,
        "name": agent_name,
        "created_date": datetime.now(timezone.utc).isoformat(),
        "version": "0.1.0",
        "security_prompt": "test security prompt",
        "hosting": "test-hosting",
        "model": "test-model",
        "description": "test description",
        "last_message": "test last message",
        "last_message_datetime": datetime.now(timezone.utc).isoformat(),
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 20,
        "max_tokens": 2048,
        "stop": ["stop"],
        "frequency_penalty": 0.12,
        "presence_penalty": 0.34,
        "seed": 42,
        "current_working_directory": "/tmp/path",
    }

    agent_yml_file = agent_dir / "agent.yml"
    with agent_yml_file.open("w", encoding="utf-8") as f:
        yaml.dump(agent_data, f, default_flow_style=False)

    # Create conversation data
    timestamp = datetime.now(timezone.utc).isoformat()
    conversation = [
        {
            "role": "user",
            "content": "Hello",
            "timestamp": timestamp,
        },
        {
            "role": "assistant",
            "content": "Hi there!",
            "timestamp": timestamp,
        },
    ]

    # Save conversation to conversation.jsonl
    conversation_file = agent_dir / "conversation.jsonl"
    with open(conversation_file, "w", encoding="utf-8") as f:
        for record in conversation:
            f.write(json.dumps(record) + "\n")

    # Create execution history
    execution_history = [
        {
            "stdout": "",
            "stderr": "",
            "logging": "",
            "message": "This is a test code execution result",
            "code": "print('Hello, world!')",
            "formatted_print": "Hello, world!",
            "role": "assistant",
            "status": "success",
            "timestamp": timestamp,
            "files": [],
        }
    ]

    # Save execution history to execution_history.jsonl
    execution_history_file = agent_dir / "execution_history.jsonl"
    with open(execution_history_file, "w", encoding="utf-8") as f:
        for record in execution_history:
            f.write(json.dumps(record) + "\n")

    # Create learnings
    learnings = ["Test learning 1", "Test learning 2"]

    # Save learnings to learnings.jsonl
    learnings_file = agent_dir / "learnings.jsonl"
    with open(learnings_file, "w", encoding="utf-8") as f:
        for learning in learnings:
            f.write(json.dumps({"learning": learning}) + "\n")

    # Create plan and instruction files
    current_plan = "Test current plan"
    plan_file = agent_dir / "current_plan.txt"
    with plan_file.open("w", encoding="utf-8") as f:
        f.write(current_plan)

    instruction_details = "Test instruction details"
    instruction_file = agent_dir / "instruction_details.txt"
    with instruction_file.open("w", encoding="utf-8") as f:
        f.write(instruction_details)

    # Create context file
    test_context = {"variables": {"x": 10, "y": 20}}
    context_file = agent_dir / "context.pkl"
    with context_file.open("wb") as f:
        dill.dump(test_context, f)

    # Initialize registry
    registry = AgentRegistry(temp_agents_dir)

    # Verify agent can be loaded
    agent = registry.get_agent(agent_id)
    assert agent.id == agent_id
    assert agent.name == agent_name

    # Verify conversation can be loaded
    agent_state = registry.load_agent_state(agent_id)
    assert len(agent_state.conversation) == 2
    assert agent_state.conversation[0].role == ConversationRole.USER
    assert agent_state.conversation[0].content == "Hello"
    assert agent_state.conversation[1].role == ConversationRole.ASSISTANT
    assert agent_state.conversation[1].content == "Hi there!"
    assert len(agent_state.execution_history) == 1
    assert agent_state.execution_history[0].message == "This is a test code execution result"
    assert len(agent_state.learnings) == 2
    assert agent_state.learnings[0] == "Test learning 1"
    assert agent_state.current_plan == current_plan
    assert agent_state.instruction_details == instruction_details

    # Verify context can be loaded
    loaded_context = registry.load_agent_context(agent_id)
    assert loaded_context["variables"]["x"] == 10
    assert loaded_context["variables"]["y"] == 20


def test_migrate_legacy_agents_no_migration_needed(temp_agents_dir: Path):
    """Test that migration is skipped when agent already exists in new format."""
    # Create agents.json with test data
    agents_data = [
        {
            "id": "test-agent-1",
            "name": "Test Agent 1",
            "created_date": datetime.now(timezone.utc).isoformat(),
            "version": "0.1.0",
            "security_prompt": "test security prompt",
            "hosting": "test-hosting",
            "model": "test-model",
            "description": "test description",
            "last_message": "test last message",
            "last_message_datetime": datetime.now(timezone.utc).isoformat(),
            "temperature": 0.7,
            "top_p": 1.0,
            "top_k": 20,
            "max_tokens": 2048,
            "stop": ["stop"],
            "frequency_penalty": 0.12,
            "presence_penalty": 0.34,
            "seed": 42,
            "current_working_directory": "/tmp/path",
        }
    ]

    # Create agents.json
    agents_file = temp_agents_dir / "agents.json"
    with agents_file.open("w", encoding="utf-8") as f:
        json.dump(agents_data, f, indent=2)

    # Create agent directory and agent.yml
    agent_id = "test-agent-1"
    agents_dir = temp_agents_dir / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    agent_dir = agents_dir / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)

    # Create agent.yml file
    agent_yml_file = agent_dir / "agent.yml"
    with agent_yml_file.open("w", encoding="utf-8") as f:
        yaml.dump(agents_data[0], f, default_flow_style=False)

    # Create old conversation file
    old_conversation_file = temp_agents_dir / f"{agent_id}_conversation.json"

    # Create test conversation data
    conversation_data = {
        "version": "0.1.0",
        "conversation": [
            {
                "role": "user",
                "content": "Hello",
                "should_summarize": "true",
                "ephemeral": "false",
                "summarized": "false",
                "is_system_prompt": "false",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "files": None,
                "should_cache": "true",
            }
        ],
        "execution_history": [],
        "learnings": [],
        "current_plan": None,
        "instruction_details": None,
    }

    with old_conversation_file.open("w", encoding="utf-8") as f:
        json.dump(conversation_data, f, indent=2)

    # Initialize registry which should trigger migration
    registry = AgentRegistry(temp_agents_dir)

    # Verify agent was not migrated (conversation.jsonl should not exist)
    conversation_file = agent_dir / "conversation.jsonl"
    assert not conversation_file.exists()

    # Verify agent can be loaded
    agent = registry.get_agent(agent_id)
    assert agent.id == agent_id
    assert agent.name == "Test Agent 1"


def test_get_agent_system_prompt(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Test Agent"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="test security prompt",
            hosting="test-hosting",
            model="test-model",
            description="test description",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Create a system prompt file
    agent_dir = temp_agents_dir / "agents" / agent.id
    system_prompt_path = agent_dir / "system_prompt.md"
    test_prompt = "This is a test system prompt for the agent."

    with system_prompt_path.open("w", encoding="utf-8") as f:
        f.write(test_prompt)

    # Get the system prompt and verify it matches
    retrieved_prompt = registry.get_agent_system_prompt(agent.id)
    assert retrieved_prompt == test_prompt

    # Test getting system prompt for non-existent file
    system_prompt_path.unlink()
    empty_prompt = registry.get_agent_system_prompt(agent.id)
    assert empty_prompt == ""

    # Test getting system prompt for non-existent agent
    with pytest.raises(KeyError):
        registry.get_agent_system_prompt("non-existent-id")


def test_import_agent_and_export_agent_roundtrip(temp_agents_dir: Path):
    """Test import_agent and export_agent roundtrip."""
    registry = AgentRegistry(temp_agents_dir)
    # Create an agent
    agent = registry.create_agent(
        AgentEditFields(
            name="ExportImportAgent",
            security_prompt="prompt",
            hosting="host",
            model="model",
            description="desc",
            last_message="msg",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.5,
            top_p=0.9,
            top_k=10,
            max_tokens=100,
            stop=["stop"],
            frequency_penalty=0.1,
            presence_penalty=0.2,
            seed=123,
            current_working_directory="/tmp",
        )
    )
    # Export the agent. The import happens inside the block because the
    # archive must still exist while it is read.
    with registry.exported_agent_archive(agent.id) as (zip_path, filename):
        assert zip_path.exists()
        # Import the agent (should create a new agent with a new id)
        outcome = registry.import_agent(zip_path)
        imported_agent = outcome.agent
        renamed_from = outcome.renamed_from
    assert imported_agent.id != agent.id
    assert registry.get_agent(agent.id) == agent
    # The registry already holds this agent's name, so the roundtrip lands under
    # the contract's suffix rather than beside it (contract §3.6).
    assert imported_agent.name == f"{agent.name}-2"
    assert renamed_from == agent.name
    assert imported_agent.security_prompt == agent.security_prompt
    assert imported_agent.model == ""
    assert imported_agent.hosting == ""
    assert imported_agent.description == agent.description
    assert imported_agent.last_message == ""
    assert imported_agent.tags == agent.tags
    assert imported_agent.categories == agent.categories


def _export_fixture_agent(registry: AgentRegistry, name: str):
    """Create a minimal agent for the export-cleanup tests."""
    return registry.create_agent(
        AgentEditFields(
            name=name,
            security_prompt="prompt",
            hosting="host",
            model="model",
            description="desc",
            last_message="msg",
            tags=[],
            categories=[],
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
    )


def test_exported_agent_archive_removes_the_temp_dir(temp_agents_dir: Path):
    """The context manager reclaims the export dir on the SUCCESS path.

    Regression guard for a leak that reached users: ``export_agent`` removed
    its temp dir only in the ``except`` branch, so every successful export left
    a directory containing a full agent zip behind forever.
    """
    registry = AgentRegistry(temp_agents_dir)
    agent = _export_fixture_agent(registry, "ExportCleanup")

    with registry.exported_agent_archive(agent.id) as (zip_path, filename):
        assert zip_path.exists()
        assert filename == "ExportCleanup.zip"
        temp_dir = zip_path.parent

    assert not temp_dir.exists()


def test_exported_agent_archive_removes_the_temp_dir_on_error(temp_agents_dir: Path):
    """A failure inside the block must not strand the directory either.

    The upload callers raise from inside the ``with`` (a failed Radient push
    becomes an HTTPException), so the error path is the common one in
    production, not an edge case.
    """
    registry = AgentRegistry(temp_agents_dir)
    agent = _export_fixture_agent(registry, "ExportCleanupError")

    temp_dir: Path | None = None
    with pytest.raises(RuntimeError, match="upload failed"):
        with registry.exported_agent_archive(agent.id) as (zip_path, _):
            temp_dir = zip_path.parent
            assert temp_dir.exists()
            raise RuntimeError("upload failed")

    assert temp_dir is not None
    assert not temp_dir.exists()


@pytest.mark.parametrize(
    "agent_name, expected_filename",
    [
        ("../../evil", "evil.zip"),
        ("a/b", "b.zip"),
        ("/etc/passwd", "passwd.zip"),
        # A name that degenerates to nothing once separators are stripped must
        # still yield a usable filename rather than a bare ".zip" or a path.
        ("..", "agent.zip"),
        ("/", "agent.zip"),
        # Windows-style separators are normalised too: the name travels in
        # agent.yml, so the OS that wrote it is not the OS that reads it.
        (r"..\..\evil", "evil.zip"),
    ],
)
def test_export_filename_cannot_escape_the_temp_dir(
    temp_agents_dir: Path, tmp_path: Path, monkeypatch, agent_name: str, expected_filename: str
):
    """A traversal-shaped agent name must not steer the archive out of its temp dir.

    The name is attacker-controllable: ``import_agent`` preserves it verbatim
    from a downloaded agent's ``agent.yml``. With the filename derived from the
    raw name, ``zip_path.parent`` was NOT the ``mkdtemp()`` directory — for
    ``../../evil`` it resolved two levels up — so the cleanup
    ``shutil.rmtree(zip_path.parent)`` deleted an unrelated tree, and the zip
    itself was written outside the temp dir.

    ``tempfile.tempdir`` is redirected into a sandbox so that a regression
    destroys only this test's scratch space, and ``precious`` proves the blast
    radius concretely rather than by inspecting the path alone.
    """
    import tempfile

    sandbox = tmp_path / "sandbox"
    scratch = sandbox / "tmp"
    scratch.mkdir(parents=True)
    precious = sandbox / "precious"
    precious.mkdir()
    (precious / "keepme.txt").write_text("do not delete", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    registry = AgentRegistry(temp_agents_dir)
    agent = _export_fixture_agent(registry, agent_name)

    with registry.exported_agent_archive(agent.id) as (zip_path, filename):
        # The filename is a plain basename, so it can never redirect the write.
        assert filename == expected_filename
        assert "/" not in filename and "\\" not in filename
        assert zip_path.name == filename
        # The archive lives inside the sandbox's temp root, not above it.
        assert scratch in zip_path.resolve().parents
        assert zip_path.exists()
        temp_dir = zip_path.parent

    # Cleanup removed the directory the export created...
    assert not temp_dir.exists()
    # ...and nothing outside it.
    assert precious.is_dir()
    assert (precious / "keepme.txt").read_text(encoding="utf-8") == "do not delete"
    assert scratch.is_dir()


def test_export_cleanup_survives_a_filename_sanitisation_regression(
    temp_agents_dir: Path, tmp_path: Path, monkeypatch
):
    """Cleanup targets the directory export CREATED, not one derived from the name.

    Belt and braces beside :func:`_export_archive_filename`: this simulates a
    future regression that lets a traversal-shaped name reach the archive path
    again, and pins that cleanup still removes only the ``mkdtemp()``
    directory. With cleanup deriving its target from ``zip_path.parent`` this
    deletes ``sibling`` instead; with the captured directory it cannot.
    """
    import tempfile

    from local_operator import agents as agents_module

    sandbox = tmp_path / "sandbox"
    scratch = sandbox / "tmp"
    scratch.mkdir(parents=True)
    sibling = sandbox / "sibling"
    sibling.mkdir()
    (sibling / "keepme.txt").write_text("do not delete", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    # Re-introduce the unsafe filename. Two levels up from the mkdtemp dir
    # (``sandbox/tmp/tmpXXXX``) resolves to ``sandbox``, so a cleanup deriving
    # its target from ``zip_path.parent`` would delete ``sibling`` with it.
    monkeypatch.setattr(
        agents_module, "_export_archive_filename", lambda _name: "../../regressed.zip"
    )

    # Record the directory the export actually creates, so the assertion pins
    # that exact directory rather than inferring one from the archive path.
    created_dirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _recording_mkdtemp(*args, **kwargs):
        made = real_mkdtemp(*args, **kwargs)
        created_dirs.append(Path(made))
        return made

    monkeypatch.setattr(tempfile, "mkdtemp", _recording_mkdtemp)

    registry = AgentRegistry(temp_agents_dir)
    agent = _export_fixture_agent(registry, "RepointedName")

    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        # The simulated regression really did place the archive outside the
        # temp dir — otherwise this test would prove nothing.
        assert zip_path.exists()
        assert created_dirs
        assert zip_path.resolve().parent != created_dirs[-1]

    # The temp dir the export created is gone...
    assert not created_dirs[-1].exists()
    # ...and the unrelated sibling tree is untouched.
    assert sibling.is_dir()
    assert (sibling / "keepme.txt").read_text(encoding="utf-8") == "do not delete"
    assert scratch.is_dir()


def test_export_strips_conversation_history(temp_agents_dir: Path):
    """A published archive is the instruction set, never the operator's history."""
    registry = AgentRegistry(temp_agents_dir)
    agent = registry.create_agent(
        AgentEditFields(
            name="PrivateHistory",
            security_prompt="prompt",
            hosting="host",
            model="model",
            description="desc",
            last_message="secret last message",
            tags=[],
            categories=[],
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
    )
    registry.set_agent_system_prompt(agent.id, "You review Python.")
    registry.save_agent_state(
        agent.id,
        AgentState(
            version="",
            conversation=[
                ConversationRecord(role=ConversationRole.USER, content="do not publish me")
            ],
            execution_history=[],
            learnings=["private learning"],
            current_plan="secret plan",
            instruction_details="secret details",
            agent_system_prompt="You review Python.",
        ),
    )
    # The archive is read entirely within this block, so the context manager
    # owns its temp dir — the bare export_agent() left one behind per run.
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        with zipfile.ZipFile(zip_path, "r") as archive:
            names = set(archive.namelist())
        assert "agent.yml" in names
        assert "system_prompt.md" in names
        assert "conversation.jsonl" not in names
        assert "execution_history.jsonl" not in names
        assert "learnings.jsonl" not in names
        assert "schedules.jsonl" not in names
        assert "context.pkl" not in names
        assert "current_plan.txt" not in names
        assert "instruction_details.txt" not in names
        with zipfile.ZipFile(zip_path, "r") as archive:
            dumped = yaml.safe_load(archive.read("agent.yml"))
        assert dumped["last_message"] == ""


def test_import_strips_history_from_an_older_archive(temp_agents_dir: Path):
    """A hub zip from before the strip still must not land private history."""
    registry = AgentRegistry(temp_agents_dir)
    zip_path = temp_agents_dir / "leaky.zip"
    agent_data = {
        "id": "leaky-agent",
        "name": "Leaky",
        "created_date": datetime.now(timezone.utc).isoformat(),
        "version": "0.1.0",
        "security_prompt": "",
        "hosting": "",
        "model": "",
        "description": "desc",
        "last_message": "",
        "last_message_datetime": datetime.now(timezone.utc).isoformat(),
        "current_working_directory": ".",
        "tags": [],
        "categories": [],
    }
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("agent.yml", yaml.dump(agent_data))
        zip_file.writestr("system_prompt.md", "You are a specialist.")
        zip_file.writestr("conversation.jsonl", '{"content": "private"}\n')
        zip_file.writestr("learnings.jsonl", '{"learning": "secret"}\n')
        zip_file.writestr("context.pkl", b"not-a-real-pickle")
    outcome = registry.import_agent(zip_path)
    imported = outcome.agent
    imported_dir = registry.agents_dir / imported.id
    assert (imported_dir / "system_prompt.md").read_text() == "You are a specialist."
    assert (
        not (imported_dir / "conversation.jsonl").exists()
        or (imported_dir / "conversation.jsonl").stat().st_size == 0
    )
    assert (
        not (imported_dir / "learnings.jsonl").exists()
        or (imported_dir / "learnings.jsonl").stat().st_size == 0
    )
    assert not (imported_dir / "context.pkl").exists()
    state = registry.load_agent_state(imported.id)
    assert state.conversation == []
    assert state.learnings == []


def test_import_agent_rejects_zip_with_path_traversal(temp_agents_dir: Path):
    """Import should reject archives containing unsafe traversal paths."""
    registry = AgentRegistry(temp_agents_dir)
    zip_path = temp_agents_dir / "unsafe-agent.zip"

    agent_data = {
        "id": "unsafe-agent-id",
        "name": "Unsafe Agent",
        "created_date": datetime.now(timezone.utc).isoformat(),
        "version": "0.1.0",
    }

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("../agent.yml", yaml.dump(agent_data))
        zip_file.writestr("agent.yml", yaml.dump(agent_data))

    with pytest.raises(ValueError, match="Unsafe file path in ZIP"):
        registry.import_agent(zip_path)


def test_import_agent_skips_context_pickle(temp_agents_dir: Path):
    """Import should ignore context.pkl to avoid loading untrusted serialized context."""
    registry = AgentRegistry(temp_agents_dir)
    zip_path = temp_agents_dir / "agent-with-context.zip"

    agent_data = {
        "id": "import-context-agent",
        "name": "Import Context Agent",
        "created_date": datetime.now(timezone.utc).isoformat(),
        "version": "0.1.0",
        "security_prompt": "Test security prompt",
        "hosting": "openrouter",
        "model": "openai/gpt-4o-mini",
        "description": "Agent with context payload",
        "last_message": "",
        "last_message_datetime": datetime.now(timezone.utc).isoformat(),
        "current_working_directory": "/tmp/old-path",
    }

    context_payload = {"variables": {"x": 123}}
    context_bytes = io.BytesIO()
    dill.dump(context_payload, context_bytes)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("agent.yml", yaml.dump(agent_data))
        zip_file.writestr("conversation.jsonl", "")
        zip_file.writestr("execution_history.jsonl", "")
        zip_file.writestr("learnings.jsonl", "")
        zip_file.writestr("context.pkl", context_bytes.getvalue())

    outcome = registry.import_agent(zip_path)
    imported_agent = outcome.agent
    imported_agent_dir = registry.agents_dir / imported_agent.id

    assert not (imported_agent_dir / "context.pkl").exists()
    assert registry.load_agent_context(imported_agent.id) is None


def test_upload_agent_to_radient_new_and_overwrite(tmp_path: Path):
    """Test upload_agent_to_radient for new and overwrite modes."""
    from unittest.mock import MagicMock

    from local_operator.agents import AgentEditFields, AgentRegistry

    registry = AgentRegistry(tmp_path)
    agent = registry.create_agent(
        AgentEditFields(
            name="RadientAgent",
            security_prompt="test security prompt",
            hosting="test-hosting",
            model="test-model",
            description="test description",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )
    # Mirrors the production upload callers, which hold the archive only for
    # the duration of the upload and let the context manager reclaim it.
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        radient_client = MagicMock()
        # New agent upload
        radient_client.upload_agent_to_marketplace.return_value = "market-id"
        result = registry.upload_agent_to_radient(radient_client, None, zip_path)
        assert result == "market-id"
        radient_client.upload_agent_to_marketplace.assert_called_once_with(zip_path)
        # Overwrite agent upload
        radient_client.reset_mock()
        radient_client.overwrite_agent_in_marketplace.return_value = None
        result = registry.upload_agent_to_radient(radient_client, "existing-id", zip_path)
        assert result is None
        radient_client.overwrite_agent_in_marketplace.assert_called_once_with(
            "existing-id", zip_path
        )


def test_a_probe_that_could_not_answer_does_not_become_a_new_listing(tmp_path: Path):
    """A failed existence check is not evidence that the hub does not hold the agent.

    This used to be swallowed — ``except Exception`` then carry on "as if the
    agent doesn't exist" — so a 500, a timeout or an auth failure on the probe
    published a SECOND listing under the same name while the caller reported an
    overwrite. Only ``get_agent``'s own 404 (``None``) means absent.
    """
    from unittest.mock import MagicMock

    from local_operator.agents import AgentEditFields, AgentRegistry

    registry = AgentRegistry(tmp_path)
    agent = registry.create_agent(AgentEditFields.model_validate({"name": "ProbeFails"}))
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        radient_client = MagicMock()
        radient_client.get_agent.side_effect = RuntimeError(
            'HTTP 500, Response Body: {"error":"boom"}'
        )
        with pytest.raises(RuntimeError, match="HTTP 500"):
            registry.upload_agent_to_radient(radient_client, "existing-id", zip_path)
        radient_client.upload_agent_to_marketplace.assert_not_called()
        radient_client.overwrite_agent_in_marketplace.assert_not_called()


def test_a_404_from_the_probe_is_a_create_and_returns_the_new_id(tmp_path: Path):
    """``None`` is the hub's 404, and the create names its own result.

    A LOCAL id lands here every time: nothing aligns a local uuid with a hub
    listing id, so the returned id is the only handle a user has on the listing
    that was just created.
    """
    from unittest.mock import MagicMock

    from local_operator.agents import AgentEditFields, AgentRegistry

    registry = AgentRegistry(tmp_path)
    agent = registry.create_agent(AgentEditFields.model_validate({"name": "ProbeCreates"}))
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        radient_client = MagicMock()
        radient_client.get_agent.return_value = None
        radient_client.upload_agent_to_marketplace.return_value = "hub-listing-7"
        result = registry.upload_agent_to_radient(radient_client, "local-uuid", zip_path)
        assert result == "hub-listing-7"
        radient_client.overwrite_agent_in_marketplace.assert_not_called()


def test_download_agent_from_radient(tmp_path: Path):
    """Test download_agent_from_radient."""
    from unittest.mock import MagicMock

    from local_operator.agents import AgentEditFields, AgentRegistry

    registry = AgentRegistry(tmp_path)
    # Prepare a zip file to simulate download
    agent = registry.create_agent(
        AgentEditFields(
            name="DownloadAgent",
            security_prompt="test security prompt",
            hosting="test-hosting",
            model="test-model",
            description="test description",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )
    # Only the BYTES outlive the block, so the archive itself is reclaimed.
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        zip_bytes = zip_path.read_bytes()
    # Mock radient_client
    radient_client = MagicMock()

    def fake_download(agent_id, dest_path, *, with_credential=False):
        assert with_credential is False  # the public pull stays anonymous
        dest_path.write_bytes(zip_bytes)

    radient_client.download_agent_from_marketplace.side_effect = fake_download
    outcome = registry.download_agent_from_radient(radient_client, "market-id")
    imported_agent = outcome.agent
    renamed_from = outcome.renamed_from
    # The pulled profile is the one exported from THIS registry, so its name is
    # already held here: the pull lands under the contract's suffix and reports
    # what it was renamed from (contract §3.6).
    assert imported_agent.name == "DownloadAgent-2"
    assert renamed_from == "DownloadAgent"
    original = registry.get_agent_by_name("DownloadAgent")
    assert original is not None and original.id == agent.id


def test_download_agent_from_radient_forwards_the_credential_flag(tmp_path: Path) -> None:
    """An org pull asks the client to prove membership; the default stays anonymous.

    The hub answers an ORGANIZATION row 404 unless the request proves a member
    (design §8.2), so the org pull path must be able to send the signed-in
    person's bearer (§8.3) without changing what the public pull sends
    (§11 R-6).
    """
    from unittest.mock import MagicMock

    from local_operator.agents import AgentEditFields, AgentRegistry

    registry = AgentRegistry(tmp_path)
    agent = registry.create_agent(AgentEditFields.model_validate({"name": "OrgPullSource"}))
    with registry.exported_agent_archive(agent.id) as (zip_path, _):
        zip_bytes = zip_path.read_bytes()

    seen: dict[str, object] = {}

    def fake_download(agent_id, dest_path, *, with_credential=False):
        seen["agent_id"] = agent_id
        seen["with_credential"] = with_credential
        dest_path.write_bytes(zip_bytes)

    client = MagicMock()
    client.download_agent_from_marketplace.side_effect = fake_download
    registry.download_agent_from_radient(client, "hub-id", with_credential=True)

    assert seen == {"agent_id": "hub-id", "with_credential": True}


def test_set_agent_system_prompt(temp_agents_dir: Path):
    registry = AgentRegistry(temp_agents_dir)
    agent_name = "Test Agent"
    agent = registry.create_agent(
        AgentEditFields(
            name=agent_name,
            security_prompt="test security prompt",
            hosting="test-hosting",
            model="test-model",
            description="test description",
            last_message="",
            tags=["test-tag1", "test-tag2"],
            categories=["test-category1", "test-category2"],
            temperature=0.7,
            top_p=1.0,
            top_k=None,
            max_tokens=2048,
            stop=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            seed=None,
            current_working_directory=None,
        )
    )

    # Set the system prompt
    test_prompt = "This is a new system prompt for the agent."
    registry.set_agent_system_prompt(agent.id, test_prompt)

    # Verify the prompt was written to file
    agent_dir = temp_agents_dir / "agents" / agent.id
    system_prompt_path = agent_dir / "system_prompt.md"
    assert system_prompt_path.exists()

    with system_prompt_path.open("r", encoding="utf-8") as f:
        saved_prompt = f.read()

    assert saved_prompt == test_prompt

    # Test setting system prompt for non-existent agent
    with pytest.raises(KeyError):
        registry.set_agent_system_prompt("non-existent-id", "Test prompt")

    # Test error handling when writing fails

    # Create a mock that raises IOError when writing
    original_open = open

    def mock_open_that_fails(*args, **kwargs):
        # THE FAILURE IS MOCKED AT THE DIRECTORY, not at ``system_prompt.md`` itself:
        # the write stages beside the target and swaps it in (``_write_text_atomically``,
        # so a concurrent reader never sees a half-written prompt), which means the file
        # handed to ``open`` is the staging name. What the test is about — a failed write
        # surfaced as ``IOError`` — is unchanged, and it still fails the real write.
        if args and "w" in args[1] and Path(args[0]).parent == agent_dir:
            raise IOError("Simulated write error")
        return original_open(*args, **kwargs)

    # Apply the mock and test
    with pytest.raises(IOError):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("builtins.open", mock_open_that_fails)
            registry.set_agent_system_prompt(agent.id, "This should fail")


def test_migrate_agents_dir(temp_agents_dir: Path):
    """Test migration of agents from nested directory structure."""
    registry = AgentRegistry(temp_agents_dir)

    # Create a nested agents directory structure
    nested_dir = temp_agents_dir / "agents" / "agents"
    nested_dir.mkdir(parents=True, exist_ok=True)

    # Create a test agent in the nested directory
    test_agent_id = "test-nested-agent"
    test_agent_dir = nested_dir / test_agent_id
    test_agent_dir.mkdir(parents=True, exist_ok=True)

    # Create some test files in the nested agent directory
    test_agent_yml = test_agent_dir / "agent.yml"
    test_agent_yml.write_text("name: Test Nested Agent")

    test_conversation = test_agent_dir / "conversation.jsonl"
    test_conversation.write_text('{"role": "user", "content": "Hello"}\n')

    # Run the migration
    registry.migrate_agents_dir()

    # Verify the agent was migrated to the correct location
    migrated_dir = temp_agents_dir / "agents" / test_agent_id
    assert migrated_dir.exists()
    assert (migrated_dir / "agent.yml").exists()
    assert (migrated_dir / "conversation.jsonl").exists()

    # Verify the content was preserved
    assert (migrated_dir / "agent.yml").read_text() == "name: Test Nested Agent"
    assert (
        migrated_dir / "conversation.jsonl"
    ).read_text() == '{"role": "user", "content": "Hello"}\n'

    # Verify the original nested directory no longer contains the agent
    assert not (nested_dir / test_agent_id).exists()


def test_migrate_agents_dir_with_existing_target(temp_agents_dir: Path):
    """Test migration when target directory already exists."""
    registry = AgentRegistry(temp_agents_dir)

    # Create a nested agents directory structure
    nested_dir = temp_agents_dir / "agents" / "agents"
    nested_dir.mkdir(parents=True, exist_ok=True)

    # Create a test agent in the nested directory
    test_agent_id = "test-existing-agent"
    test_agent_dir = nested_dir / test_agent_id
    test_agent_dir.mkdir(parents=True, exist_ok=True)

    # Create a file in the nested agent directory
    (test_agent_dir / "agent.yml").write_text("name: Nested Agent")

    # Create the same agent directory in the target location
    target_dir = temp_agents_dir / "agents" / test_agent_id
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "agent.yml").write_text("name: Existing Agent")

    # Run the migration
    registry.migrate_agents_dir()

    # Verify the existing agent was not overwritten
    assert (target_dir / "agent.yml").read_text() == "name: Existing Agent"

    # The nested directory should still exist since we skip migration when target exists
    assert (nested_dir / test_agent_id).exists()


def test_migrate_agents_dir_error_handling(temp_agents_dir: Path, monkeypatch):
    """Test error handling during migration."""
    registry = AgentRegistry(temp_agents_dir)

    # Create a nested agents directory structure
    nested_dir = temp_agents_dir / "agents" / "agents"
    nested_dir.mkdir(parents=True, exist_ok=True)

    # Create a test agent in the nested directory
    test_agent_id = "test-error-agent"
    test_agent_dir = nested_dir / test_agent_id
    test_agent_dir.mkdir(parents=True, exist_ok=True)

    # Create a file in the nested agent directory
    (test_agent_dir / "agent.yml").write_text("name: Error Agent")

    # Mock shutil.copy2 to raise an exception
    def mock_copy2_error(src, dst):
        raise IOError("Simulated copy error")

    monkeypatch.setattr(shutil, "copy2", mock_copy2_error)

    # Run the migration - should not raise exception but log error
    registry.migrate_agents_dir()

    # The nested directory should still exist since migration failed
    assert (nested_dir / test_agent_id).exists()

    # The half-written target is now rolled back rather than left behind. It
    # previously survived as an empty directory, which the ``target_dir.exists()``
    # skip then treated as "already migrated" on every later start, stranding
    # the agent in the nested dir forever while the registry reported it absent.
    target_dir = temp_agents_dir / "agents" / test_agent_id
    assert not target_dir.exists()


def _valid_agent_yaml(agent_id: str, name: str) -> str:
    """Minimal agent.yml that ``AgentData`` accepts, for filesystem fixtures."""
    return yaml.safe_dump(
        {
            "id": agent_id,
            "name": name,
            "created_date": datetime.now(timezone.utc).isoformat(),
            "version": "1.0.0",
        }
    )


def test_empty_legacy_nested_dir_does_not_break_strict_reads(temp_agents_dir: Path):
    """An empty ``agents/agents/`` must not brick profile launch or team attach.

    The operator-facing regression: the old migration left this directory
    behind forever, the metadata scan counted it as an unreadable agent, and
    ``require_complete_metadata`` therefore raised on every profile launch and
    ``/team`` attach with advice that named nothing repairable.
    """
    registry = AgentRegistry(temp_agents_dir)
    registry.create_agent(
        AgentEditFields(
            name="Real Agent",
            security_prompt=None,
            hosting=None,
            model=None,
            description=None,
            tags=None,
            categories=None,
            last_message=None,
            temperature=None,
            top_p=None,
            top_k=None,
            max_tokens=None,
            stop=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            current_working_directory=None,
        )
    )

    nested_dir = temp_agents_dir / "agents" / "agents"
    nested_dir.mkdir(parents=True, exist_ok=True)

    # Scan directly: the leftover must not clear completeness even before the
    # migration has had a chance to remove it.
    registry._refresh_agents_metadata()
    registry.require_complete_metadata()
    assert len(registry.list_agents()) == 1

    # And a fresh registry heals the machine, because __init__ migrates.
    healed = AgentRegistry(temp_agents_dir)
    healed.require_complete_metadata()
    assert not nested_dir.exists()


def test_non_agent_directories_are_tolerated(temp_agents_dir: Path):
    """A stray directory is not an agent, so it is not a failed agent read."""
    registry = AgentRegistry(temp_agents_dir)
    agent_dir = temp_agents_dir / "agents" / "good-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yml").write_text(_valid_agent_yaml("good-agent", "Good"))

    (temp_agents_dir / "agents" / ".DS_Store").mkdir()
    (temp_agents_dir / "agents" / "tmp-scratch").mkdir()
    (temp_agents_dir / "agents" / "notes.txt").write_text("not a directory")

    registry._refresh_agents_metadata()
    registry.require_complete_metadata()
    assert "good-agent" in {agent.id for agent in registry.list_agents()}


def test_malformed_agent_yml_still_fails_strict_reads(temp_agents_dir: Path):
    """The safety check must survive the tolerance added above.

    A directory that HAS an ``agent.yml`` which cannot be parsed is a genuine
    unreadable definition. Skipping it would let profile resolution fall
    through to the packaged role of the same name, so it must still raise.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    broken_dir = temp_agents_dir / "agents" / "broken-agent"
    broken_dir.mkdir(parents=True, exist_ok=True)
    (broken_dir / "agent.yml").write_text("name: [unclosed\n:::not yaml")

    registry._refresh_agents_metadata()
    assert registry._metadata_complete is False
    with pytest.raises(ProfileRegistryUnavailable) as excinfo:
        registry.require_complete_metadata()

    # The count is actionable; the path must NOT cross the transport boundary.
    assert "1 agent definition could not be read" in str(excinfo.value)
    assert str(broken_dir) not in str(excinfo.value)
    assert registry._incomplete_agent_dirs == [broken_dir]


def test_agent_yml_failing_validation_still_fails_strict_reads(temp_agents_dir: Path):
    """Parseable YAML that is not a valid ``AgentData`` is also incomplete."""
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    invalid_dir = temp_agents_dir / "agents" / "invalid-agent"
    invalid_dir.mkdir(parents=True, exist_ok=True)
    (invalid_dir / "agent.yml").write_text("id: invalid-agent\nname: Missing Fields\n")

    registry._refresh_agents_metadata()
    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()


def test_migrate_agents_dir_removes_drained_nested_dir(temp_agents_dir: Path):
    """Once drained, the legacy nested directory itself is removed."""
    registry = AgentRegistry(temp_agents_dir)

    nested_dir = temp_agents_dir / "agents" / "agents"
    agent_dir = nested_dir / "migrated-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yml").write_text(_valid_agent_yaml("migrated-agent", "Moved"))
    (agent_dir / "conversation.jsonl").write_text('{"role": "user"}\n')

    registry.migrate_agents_dir()

    target_dir = temp_agents_dir / "agents" / "migrated-agent"
    assert (target_dir / "agent.yml").exists()
    assert (target_dir / "conversation.jsonl").read_text() == '{"role": "user"}\n'
    assert not nested_dir.exists()


def test_migrate_agents_dir_keeps_nested_dir_when_child_fails(temp_agents_dir: Path, monkeypatch):
    """A child that failed to migrate keeps its data AND keeps the directory.

    Removal is ``rmdir``-style precisely so a real migration failure stays
    visible instead of being silently deleted with the agent's data.
    """
    registry = AgentRegistry(temp_agents_dir)

    nested_dir = temp_agents_dir / "agents" / "agents"
    agent_dir = nested_dir / "stuck-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yml").write_text("name: Stuck Agent")

    def mock_copy2_error(src, dst):
        raise IOError("Simulated copy error")

    monkeypatch.setattr(shutil, "copy2", mock_copy2_error)

    registry.migrate_agents_dir()

    assert nested_dir.exists()
    assert (agent_dir / "agent.yml").read_text() == "name: Stuck Agent"


def test_migrate_agents_dir_keeps_nested_dir_when_target_exists(temp_agents_dir: Path):
    """A child skipped because its target exists also keeps the nested dir."""
    registry = AgentRegistry(temp_agents_dir)

    nested_dir = temp_agents_dir / "agents" / "agents"
    agent_dir = nested_dir / "dup-agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yml").write_text("name: Nested Agent")

    target_dir = temp_agents_dir / "agents" / "dup-agent"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "agent.yml").write_text("name: Existing Agent")

    registry.migrate_agents_dir()

    assert nested_dir.exists()
    assert (agent_dir / "agent.yml").read_text() == "name: Nested Agent"
    assert (target_dir / "agent.yml").read_text() == "name: Existing Agent"


def _seed_valid_agent(agents_root: Path, agent_id: str = "good-agent") -> Path:
    """A healthy agent beside the broken one, so a raise cannot be vacuous."""
    agent_dir = agents_root / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "agent.yml").write_text(_valid_agent_yaml(agent_id, "Good"))
    return agent_dir


def test_agent_yml_dangling_symlink_still_fails_strict_reads(temp_agents_dir: Path):
    """A dangling ``agent.yml`` symlink is a broken agent, not a stray directory.

    ``Path.exists()`` follows symlinks, so the target failing to resolve made
    this look like "no agent.yml here" and took the tolerant skip branch. The
    strict path then reported a clean registry and ``resolve_profile`` fell
    through to the packaged role of the same name -- the exact silent
    substitution the completeness rule exists to prevent.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    broken_dir = agents_root / "broken-agent"
    broken_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(agents_root / "nowhere.yml", broken_dir / "agent.yml")

    registry._refresh_agents_metadata()
    assert registry._metadata_complete is False
    assert registry._incomplete_agent_dirs == [broken_dir]
    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()


def test_agent_yml_symlink_loop_still_fails_strict_reads(temp_agents_dir: Path):
    """A self-referential ``agent.yml`` symlink is unreadable, not absent."""
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    broken_dir = agents_root / "looped-agent"
    broken_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(broken_dir / "agent.yml", broken_dir / "agent.yml")

    registry._refresh_agents_metadata()
    assert registry._incomplete_agent_dirs == [broken_dir]
    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()


def test_missing_agent_yml_with_data_files_still_fails_strict_reads(temp_agents_dir: Path):
    """A deleted ``agent.yml`` beside surviving history is a BROKEN agent.

    The distinction the rule turns on: an empty directory is not an agent, but
    a directory still holding ``conversation.jsonl`` plainly was one, so its
    missing definition is a failed read and must keep raising.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    broken_dir = agents_root / "gutted-agent"
    broken_dir.mkdir(parents=True, exist_ok=True)
    (broken_dir / "conversation.jsonl").write_text('{"role": "user"}\n')
    (broken_dir / "execution_history.jsonl").write_text("")

    registry._refresh_agents_metadata()
    assert registry._incomplete_agent_dirs == [broken_dir]
    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()


def test_torn_migration_target_still_fails_strict_reads(temp_agents_dir: Path):
    """The shape a half-finished ``migrate_agents_dir`` leaves behind.

    Reachable with no symlinks at all: a copy that dies before ``agent.yml``
    leaves a target holding history and no definition. Reported complete, that
    is a durable silent substitution on every later start.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    torn_dir = agents_root / "torn-agent"
    torn_dir.mkdir(parents=True, exist_ok=True)
    (torn_dir / "conversation.jsonl").write_text('{"role": "user"}\n')

    registry._refresh_agents_metadata()
    assert registry._incomplete_agent_dirs == [torn_dir]
    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()


def test_unreadable_agent_dir_still_fails_strict_reads(temp_agents_dir: Path):
    """An agent directory we cannot stat into must not read as "not an agent".

    ``os.path.lexists`` answers False on ``EACCES`` just as ``exists`` does, so
    the predicate treats any non-``ENOENT`` error as "cannot prove absence" and
    keeps the directory in the strict bucket.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    locked_dir = agents_root / "locked-agent"
    locked_dir.mkdir(parents=True, exist_ok=True)
    (locked_dir / "agent.yml").write_text(_valid_agent_yaml("locked-agent", "Locked"))
    os.chmod(locked_dir, 0o000)
    try:
        registry._refresh_agents_metadata()
        assert registry._incomplete_agent_dirs == [locked_dir]
        with pytest.raises(ProfileRegistryUnavailable):
            registry.require_complete_metadata()
    finally:
        # Restore access so tmp_path teardown can remove the tree.
        os.chmod(locked_dir, 0o755)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
def test_a_fifo_agent_yml_is_unreadable_not_a_hang(temp_agents_dir: Path):
    """QA round 2 Q1: a writer-less FIFO at ``agent.yml`` must not block the scan.

    The scan runs on every refresh behind ``get_agent``, i.e. on HTTP request
    threads; a blocking ``open(2)`` there wedged the whole core, ``/health``
    included. The FIFO is an unreadable definition (strict bucket), and a
    symlinked ``agent.yml`` keeps loading as it always did.
    """
    import threading

    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"
    _seed_valid_agent(agents_root)

    linked_dir = agents_root / "linked-agent"
    linked_dir.mkdir(parents=True, exist_ok=True)
    real_manifest = temp_agents_dir / "linked-agent.yml"
    real_manifest.write_text(_valid_agent_yaml("linked-agent", "Linked"))
    (linked_dir / "agent.yml").symlink_to(real_manifest)

    fifo_dir = agents_root / "fifo-agent"
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo = fifo_dir / "agent.yml"
    os.mkfifo(fifo)

    worker = threading.Thread(target=registry._refresh_agents_metadata, daemon=True)
    worker.start()
    worker.join(timeout=2.0)
    if worker.is_alive():
        # Unblock the stuck open so the daemon thread can exit, then fail.
        with open(fifo, "wb"):
            pass
        pytest.fail("the registry scan blocked on a FIFO agent.yml")
    assert registry._incomplete_agent_dirs == [fifo_dir]
    assert "linked-agent" in registry._agents


def test_vanished_agents_dir_fails_strict_reads(temp_agents_dir: Path):
    """A registry whose directory disappeared is unreadable, not empty.

    Zero-because-vanished and zero-because-empty are indistinguishable to the
    strict path, and treating the first as success resolves every role to a
    packaged seed with no warning.
    """
    from local_operator.session.errors import ProfileRegistryUnavailable

    registry = AgentRegistry(temp_agents_dir)
    _seed_valid_agent(temp_agents_dir / "agents")
    registry._refresh_agents_metadata()
    registry.require_complete_metadata()

    shutil.rmtree(temp_agents_dir / "agents")
    registry._refresh_agents_metadata()

    with pytest.raises(ProfileRegistryUnavailable):
        registry.require_complete_metadata()

    # The tolerant readers keep their long-standing "no agents" answer.
    assert registry.list_agents() == []


def test_torn_migration_rolls_back_and_next_start_recovers(temp_agents_dir: Path, monkeypatch):
    """A failed copy must not strand the agent in the nested directory.

    Without the rollback the half-written target satisfies the
    ``target_dir.exists()`` skip on every later start, so the definition stays
    in ``agents/agents/`` forever while the registry reports it absent.
    """
    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"

    nested_dir = agents_root / "agents"
    source_dir = nested_dir / "torn-agent"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "agent.yml").write_text(_valid_agent_yaml("torn-agent", "Torn"))
    (source_dir / "conversation.jsonl").write_text('{"role": "user"}\n')

    real_copy2 = shutil.copy2

    def copy2_failing_on_agent_yml(src, dst):
        if Path(src).name == "agent.yml":
            raise OSError(28, "No space left on device")
        return real_copy2(src, dst)

    monkeypatch.setattr(shutil, "copy2", copy2_failing_on_agent_yml)
    registry.migrate_agents_dir()
    monkeypatch.undo()

    # Rolled back: no definition-less target, and the source is untouched.
    assert not (agents_root / "torn-agent").exists()
    assert (source_dir / "agent.yml").exists()
    assert (source_dir / "conversation.jsonl").exists()

    # The next start completes the migration instead of skipping it forever.
    recovered = AgentRegistry(temp_agents_dir)
    recovered.require_complete_metadata()
    assert "torn-agent" in {agent.id for agent in recovered.list_agents()}
    assert (agents_root / "torn-agent" / "conversation.jsonl").exists()
    assert not nested_dir.exists()


def test_migrate_agents_dir_copies_agent_yml_last(temp_agents_dir: Path, monkeypatch):
    """Ordering is load-bearing, so it is asserted rather than assumed.

    ``agent.yml`` last means an interrupted copy can never leave a target that
    looks like a healthy agent while its history is missing.
    """
    registry = AgentRegistry(temp_agents_dir)

    nested_dir = temp_agents_dir / "agents" / "agents"
    source_dir = nested_dir / "ordered-agent"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "agent.yml").write_text(_valid_agent_yaml("ordered-agent", "Ordered"))
    (source_dir / "conversation.jsonl").write_text("")
    (source_dir / "learnings.jsonl").write_text("")

    copied: list[str] = []
    real_copy2 = shutil.copy2

    def recording_copy2(src, dst):
        copied.append(Path(src).name)
        return real_copy2(src, dst)

    monkeypatch.setattr(shutil, "copy2", recording_copy2)
    registry.migrate_agents_dir()

    assert copied[-1] == "agent.yml"
    assert set(copied) == {"agent.yml", "conversation.jsonl", "learnings.jsonl"}


def test_preexisting_target_is_never_removed_by_rollback(temp_agents_dir: Path, monkeypatch):
    """The rollback must only ever delete a directory this attempt created.

    Data safety is the whole reason the nested dir uses ``rmdir``; the rollback
    would undo that guarantee if it could reach an operator's real agent.
    """
    registry = AgentRegistry(temp_agents_dir)
    agents_root = temp_agents_dir / "agents"

    nested_dir = agents_root / "agents"
    source_dir = nested_dir / "dup-agent"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "agent.yml").write_text(_valid_agent_yaml("dup-agent", "Nested"))

    target_dir = agents_root / "dup-agent"
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "agent.yml").write_text(_valid_agent_yaml("dup-agent", "Existing"))
    (target_dir / "conversation.jsonl").write_text('{"role": "user"}\n')

    def always_failing_copy2(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copy2", always_failing_copy2)
    registry.migrate_agents_dir()

    # Both copies of the data survive: the pre-existing target took the skip
    # branch, so the rollback never applies to it.
    assert (target_dir / "conversation.jsonl").exists()
    assert "Existing" in (target_dir / "agent.yml").read_text()
    assert (source_dir / "agent.yml").read_text().count("Nested") == 1
    assert nested_dir.exists()


def test_profile_registry_unavailable_count_survives_attach_transport():
    """major-1: the count must reach the attach client, which rebuilds wording.

    ``/team`` attach renders from the reconstructed error, so a count that
    stops at the transport leaves that surface showing the unactionable
    sentence this detail was added to replace.
    """
    from local_operator.session.errors import (
        ProfileRegistryUnavailable,
        admission_error,
    )

    exc = ProfileRegistryUnavailable(count=3)
    assert exc.count == 3

    # The frame the runtime server puts on the wire, JSON round-tripped.
    frame = json.loads(json.dumps({"error_code": exc.code, "error_count": exc.count}))
    known = admission_error(str(frame.get("error_code", "")), frame.get("error_count"))

    assert isinstance(known, ProfileRegistryUnavailable)
    assert "3 agent definitions could not be read" in str(known)
    assert "1 agent definition could not be read" in str(
        admission_error(ProfileRegistryUnavailable.code, 1)
    )


def test_admission_error_rejects_untrusted_count_values():
    """Only a plain non-negative int renders; the far side is untrusted input.

    An older runtime sends no count at all and must degrade to the countless
    wording rather than raising, so the parameter stays optional.
    """
    from local_operator.session.errors import (
        ProfileRegistryUnavailable,
        admission_error,
    )

    countless = str(ProfileRegistryUnavailable())
    for bad in ["7; rm -rf /", {"a": 1}, [1], True, -4, 3.9, "3", None]:
        rebuilt = admission_error(ProfileRegistryUnavailable.code, bad)  # type: ignore[arg-type]
        assert str(rebuilt) == countless

    # And no path-like token ever rides along with a well-formed count.
    populated = str(admission_error(ProfileRegistryUnavailable.code, 2))
    for token in ("/Users", "/private", "/tmp", ".yml"):
        assert token not in populated


def _new_agent_fields(**overrides: Any) -> AgentEditFields:
    """An ``AgentEditFields`` with every field spelled out, as every other call
    site in this module does.

    Not stylistic: the repo's ``pyright`` run reports a partial
    ``AgentEditFields(...)`` as a call with missing arguments (the whole module
    writes them out for that reason), so a factory is how a test varies one
    field without becoming a type error.
    """
    base: dict[str, Any] = dict(
        name="New",
        security_prompt=None,
        hosting=None,
        model=None,
        description=None,
        last_message=None,
        tags=None,
        categories=None,
        temperature=None,
        top_p=None,
        top_k=None,
        max_tokens=None,
        stop=None,
        frequency_penalty=None,
        presence_penalty=None,
        seed=None,
        current_working_directory=None,
    )
    base.update(overrides)
    return AgentEditFields(**base)


def test_a_legacy_stored_zero_max_tokens_loads_and_reads_as_no_ask(temp_agents_dir: Path):
    """Review R2-m2: a STORED ``0`` must not fail the call, or the load.

    ``max_tokens`` is persisted, and it was unbounded for the whole life of the
    file, so a record written while ``0`` was accepted is still out there. Both
    read paths hand it to ``ChatRequest`` (``server/utils/operator.py`` and
    ``server/routes/speech.py`` through ``configure_model``), whose own bound is
    ``ge=1`` -- so a hard bound on the stored field would have raised on every
    call, and (worse, because ``_scan_agents_metadata`` validates every stored
    agent) turned the record into an unreadable definition. ``0`` meant "no ask
    of my own" on main, whose wire clamp used ``or``, and it means that here.
    """
    registry = AgentRegistry(temp_agents_dir)
    created = registry.create_agent(_new_agent_fields(name="Legacy"))
    # ``registry.agents_dir``, not the directory we handed in: the registry keeps
    # its definitions one level down (``<dir>/agents/<id>/agent.yml``).
    config_path = registry.agents_dir / created.id / "agent.yml"
    stored = yaml.safe_load(config_path.read_text())
    stored["max_tokens"] = 0
    config_path.write_text(yaml.safe_dump(stored))

    # It loads, and it is not counted as an unreadable agent.
    reloaded = AgentRegistry(temp_agents_dir)
    agent = reloaded.get_agent(created.id)
    assert agent is not None
    assert agent.max_tokens is None

    # And the value builds the request the server is about to send. ``0`` itself
    # could not -- that is the failure the normalisation removes.
    spec = ModelSpec(provider="openai", model_id="gpt-4o")
    request = ChatRequest(model=spec, messages=[Message.user("hi")], max_tokens=agent.max_tokens)
    assert request.max_tokens is not None
    with pytest.raises(ValidationError):
        ChatRequest(model=spec, messages=[Message.user("hi")], max_tokens=0)

    # The ingress that WRITES records refuses it, so nothing re-creates one.
    with pytest.raises(ValidationError):
        _new_agent_fields(max_tokens=0)
    with pytest.raises(ValidationError):
        _new_agent_fields(max_tokens=-1)


def test_agents_store_present_counts_both_store_shapes(tmp_path: Path) -> None:
    """The launch-path predicate must see every store shape a registry reads.

    ``AgentRegistry.__init__`` creates ``<root>/agents`` (then runs its
    migrations), so launch-path callers that must not write decide from what
    is already on disk. A legacy ``agents.json``-only root keeps resolving
    its roles — the registry reads and migrates that file — so the predicate
    counts it too, and only a truly fresh root reads as absent (review round
    1, finding 3).
    """
    root = tmp_path / "config"
    assert agents_store_present(root) is False

    (root / "agents").mkdir(parents=True)
    assert agents_store_present(root) is True

    shutil.rmtree(root / "agents")
    (root / "agents.json").write_text("[]\n", encoding="utf-8")
    assert agents_store_present(root) is True


def test_staged_agent_create_cleans_up_on_write_failure_and_ignores_dot_dirs(
    temp_agents_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staged new-agent creation leaves no half-created dir or phantom row on failure,
    and ``_scan_agents_metadata`` ignores dot-prefixed staging directories even if they
    already contain an ``agent.yml``."""
    import local_operator.agents as agents_module

    registry = AgentRegistry(temp_agents_dir)

    # A dot-prefixed staging dir containing a valid agent.yml must not load as a live row.
    stray_staging = registry.agents_dir / ".staged-agent-id.tmp123"
    stray_staging.mkdir(parents=True, exist_ok=True)
    (stray_staging / "agent.yml").write_text(_valid_agent_yaml("staged-agent-id", "Staged"))
    registry._refresh_agents_metadata()
    assert "staged-agent-id" not in {a.id for a in registry.list_agents()}
    shutil.rmtree(stray_staging)

    # Failure during staged agent.yml write leaves zero visible or dot-prefixed dirs.
    def fail_write(path: Path, text: str) -> None:
        del path, text
        raise OSError("disk full")

    monkeypatch.setattr(agents_module, "_write_text_atomically", fail_write)
    with pytest.raises(Exception, match="Failed to save agent metadata"):
        registry.create_agent(_new_agent_fields(name="Staged Fail"))

    assert list(registry.agents_dir.iterdir()) == []
    assert registry.list_agents() == []
    monkeypatch.undo()

    # Failure while touching staged .jsonl data files cleans up the staging dir.
    orig_touch = Path.touch

    def fail_schedules_touch(self: Path, *args: object, **kwargs: object) -> None:
        if self.name == "schedules.jsonl":
            raise OSError("no inodes")
        orig_touch(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "touch", fail_schedules_touch)
    with pytest.raises(Exception, match="Failed to create agent files"):
        registry.create_agent(_new_agent_fields(name="Touch Fail"))

    assert list(registry.agents_dir.iterdir()) == []
    assert registry.list_agents() == []
    monkeypatch.undo()

    # Failure on atomic os.replace cleans up the staging dir and leaves no phantom row.
    def fail_replace(src: object, dst: object) -> None:
        del src, dst
        raise OSError("rename refused")

    monkeypatch.setattr(agents_module.os, "replace", fail_replace)
    with pytest.raises(Exception, match="Failed to save agent metadata"):
        registry.create_agent(_new_agent_fields(name="Replace Fail"))

    assert list(registry.agents_dir.iterdir()) == []
    assert registry.list_agents() == []
