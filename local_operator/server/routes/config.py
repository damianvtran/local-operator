"""
Configuration management endpoints for the Local Operator API.

This module contains the FastAPI route handlers for configuration-related endpoints.
"""

import logging
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from local_operator.config import ConfigManager
from local_operator.i18n.keys import wire_errors_settings as _we
from local_operator.paths import config_dir
from local_operator.server.dependencies import get_config_manager
from local_operator.server.models.schemas import (
    ConfigResponse,
    ConfigUpdate,
    CRUDResponse,
    SystemPromptResponse,
    SystemPromptUpdate,
)
from local_operator.server.utils.executors import run_interactive

router = APIRouter(tags=["Configuration"])
logger = logging.getLogger("local_operator.server.routes.config")


def system_prompt_file() -> Path:
    """The operator's custom-instructions file, resolved per REQUEST.

    A function and not a module constant, for the reason :func:`config_dir`
    gives for its own lookup: a constant freezes whatever the first importer
    saw. Here that also broke the feature's central promise — this endpoint,
    the desktop Settings box and the session loader are supposed to be one
    file, and a hardcoded ``~/.local-operator`` diverges from the loader the
    moment ``LOCAL_OPERATOR_CONFIG_DIR`` is set (design round 27).
    """
    return config_dir() / "system_prompt.md"


@router.get(
    "/v1/config",
    response_model=CRUDResponse[ConfigResponse],
    summary="Get configuration",
    description="Retrieve the current configuration settings.",
    openapi_extra={
        "responses": {
            "200": {
                "description": "Configuration retrieved successfully",
                "content": {
                    "application/json": {
                        "example": {
                            "status": 200,
                            "message": "Configuration retrieved successfully",
                            "result": {
                                "version": "0.2.16",
                                "metadata": {
                                    "created_at": "2024-01-01T00:00:00",
                                    "last_modified": "2024-01-01T12:00:00",
                                    "description": "Local Operator configuration file",
                                },
                                "values": {
                                    "conversation_length": 100,
                                    "detail_length": 15,
                                    "max_learnings_history": 50,
                                    "hosting": "openrouter",
                                    "model_name": "openai/gpt-4o-mini",
                                    "auto_save_conversation": False,
                                },
                            },
                        }
                    }
                },
            }
        },
    },
)
async def get_config(
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
):
    """
    Retrieve the current configuration settings.
    """
    try:
        config = await run_interactive(request.app, config_manager.get_config)
        config_dict = {
            "version": config.version,
            "metadata": config.metadata,
            "values": config.values,
        }

        return CRUDResponse(
            status=200,
            message="Configuration retrieved successfully",
            result=config_dict,
        )
    except Exception as e:
        logger.exception("Error retrieving configuration")
        # Envelope per RFC §2.6: `code` for clients, `text` for readers that
        # only show the string; the exception text rides as a param, untranslated.
        raise HTTPException(
            status_code=500, detail=_we.config_retrieve_failed(error=str(e)).envelope()
        )


@router.patch(
    "/v1/config",
    response_model=CRUDResponse[ConfigResponse],
    summary="Update configuration",
    description="Update the configuration settings with new values.",
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "example": {
                            "summary": "Update Configuration Example",
                            "value": {
                                "conversation_length": 150,
                                "detail_length": 50,
                                "hosting": "openrouter",
                                "model_name": "openai/gpt-4o-mini",
                                "auto_save_conversation": True,
                            },
                        }
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "Configuration updated successfully",
                "content": {
                    "application/json": {
                        "example": {
                            "status": 200,
                            "message": "Configuration updated successfully",
                            "result": {
                                "version": "0.2.16",
                                "metadata": {
                                    "created_at": "2024-01-01T00:00:00",
                                    "last_modified": "2024-01-01T12:00:00",
                                    "description": "Local Operator configuration file",
                                },
                                "values": {
                                    "conversation_length": 150,
                                    "detail_length": 50,
                                    "max_learnings_history": 50,
                                    "hosting": "openrouter",
                                    "model_name": "openai/gpt-4o-mini",
                                    "auto_save_conversation": True,
                                },
                            },
                        }
                    }
                },
            }
        },
    },
)
async def update_config(
    config_update: ConfigUpdate,
    request: Request,
    config_manager: ConfigManager = Depends(get_config_manager),
) -> JSONResponse:
    """
    Update the configuration settings with new values.
    """
    try:
        # Filter out None values to only update provided fields
        updates = {k: v for k, v in config_update.model_dump().items() if v is not None}

        if not updates:
            raise HTTPException(status_code=400, detail=_we.no_update_fields().envelope())

        def _apply():
            config_manager.update_config(updates)
            return config_manager.get_config()

        # Update and re-read configuration off the event loop
        config = await run_interactive(request.app, _apply)
        config_dict = {
            "version": config.version,
            "metadata": config.metadata,
            "values": config.values,
        }

        response = CRUDResponse(
            status=200,
            message="Configuration updated successfully",
            result=config_dict,
        )
        return JSONResponse(status_code=200, content=jsonable_encoder(response))
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error updating configuration")
        raise HTTPException(
            status_code=500, detail=_we.config_update_failed(error=str(e)).envelope()
        )


@router.get(
    "/v1/config/system-prompt",
    response_model=CRUDResponse[SystemPromptResponse],
    summary="Get system prompt",
    description="Retrieve the current system prompt content.",
    openapi_extra={
        "responses": {
            "200": {
                "description": "System prompt retrieved successfully",
                "content": {
                    "application/json": {
                        "example": {
                            "status": 200,
                            "message": "System prompt retrieved successfully",
                            "result": {
                                "content": "You are Local Operator, an AI assistant...",
                                "last_modified": "2024-01-01T12:00:00",
                            },
                        }
                    }
                },
            },
            "204": {
                "description": "System prompt file does not exist",
                "content": {"application/json": {}},
            },
            "404": {
                "description": "System prompt file not found",
                "content": {
                    "application/json": {"example": {"detail": "System prompt file not found"}}
                },
            },
        },
    },
)
async def get_system_prompt(request: Request) -> CRUDResponse[SystemPromptResponse] | Response:
    """
    Retrieve the current system prompt content.
    """
    try:

        def _read() -> tuple[str, str] | None:
            path = system_prompt_file()
            if not path.exists():
                return None
            content = path.read_text(encoding="utf-8")
            last_modified = datetime.fromtimestamp(path.stat().st_mtime).isoformat()
            return content, last_modified

        loaded = await run_interactive(request.app, _read)
        if loaded is None:
            return Response(status_code=204)

        content, last_modified = loaded
        return CRUDResponse(
            status=200,
            message="System prompt retrieved successfully",
            result=SystemPromptResponse(content=content, last_modified=last_modified),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error retrieving system prompt")
        raise HTTPException(
            status_code=500, detail=_we.system_prompt_retrieve_failed(error=str(e)).envelope()
        )


@router.patch(
    "/v1/config/system-prompt",
    response_model=CRUDResponse[SystemPromptResponse],
    summary="Update system prompt",
    description="Update the system prompt content.",
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "example": {
                            "summary": "Update System Prompt Example",
                            "value": {
                                "content": "You are Local Operator, an AI assistant...",
                            },
                        }
                    }
                }
            }
        },
        "responses": {
            "200": {
                "description": "System prompt updated successfully",
                "content": {
                    "application/json": {
                        "example": {
                            "status": 200,
                            "message": "System prompt updated successfully",
                            "result": {
                                "content": "You are Local Operator, an AI assistant...",
                                "last_modified": "2024-01-01T12:00:00",
                            },
                        }
                    }
                },
            },
        },
    },
)
async def update_system_prompt(
    system_prompt_update: SystemPromptUpdate, request: Request
) -> JSONResponse:
    """
    Update the system prompt content.
    """
    try:

        def _write() -> str:
            path = system_prompt_file()
            # Create directory if it doesn't exist
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write the updated content to the file
            path.write_text(system_prompt_update.content, encoding="utf-8")
            # Get the updated timestamp
            return datetime.fromtimestamp(path.stat().st_mtime).isoformat()

        last_modified = await run_interactive(request.app, _write)

        response = CRUDResponse(
            status=200,
            message="System prompt updated successfully",
            result=SystemPromptResponse(
                content=system_prompt_update.content, last_modified=last_modified
            ),
        )

        return JSONResponse(status_code=200, content=jsonable_encoder(response))
    except Exception as e:
        logger.exception("Error updating system prompt")
        raise HTTPException(
            status_code=500, detail=_we.system_prompt_update_failed(error=str(e)).envelope()
        )
