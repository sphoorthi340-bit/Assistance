"""
Action Executor
===============

Executes parsed intents safely. Logs to database and emits events.
"""
import time
import math
from copy import deepcopy
from configs.settings import get_settings
from typing import Dict, Any, Optional
from backend.logger import get_logger
from backend.database import DatabaseManager
from backend.events import get_event_bus
from backend.action_engine.tool_registry import registry

logger = get_logger(__name__)

class ActionExecutor:
    def __init__(self, db=None, event_bus=None, settings=None):
        self._db = db or DatabaseManager()
        self._event_bus = event_bus or get_event_bus()
        self._settings = settings or get_settings()

    def execute(
        self, 
        intent: str, 
        parameters: Dict[str, Any], 
        confidence: Optional[float] = None, 
        user_message: Optional[str] = None,
        action_source: str = "user",
        trigger_type: str = "explicit_request",
        trigger_context: Optional[Dict[str, Any]] = None,
        confirmed: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute an action by its intent name, log the result, and emit events.
        """
        if not isinstance(intent, str):
            return {"status": "error", "message": "Invalid action name."}
        tool = registry.get_tool(intent)
        if not tool:
            error_msg = f"Tool '{intent}' not found in registry."
            logger.error(error_msg)
            self._log_and_emit(
                tool_name=intent,
                parameters=parameters,
                status="error",
                message=error_msg,
                confidence=confidence,
                user_message=user_message,
                duration_ms=0,
                action_source=action_source,
                trigger_type=trigger_type,
                trigger_context=trigger_context
            )
            return {"status": "error", "message": error_msg}

        policy = self._settings.action_engine
        if not policy.enabled:
            return {"status": "error", "message": "Action engine is disabled."}
        if tool.risk_level not in {"low", "medium", "high"}:
            return {"status": "error", "message": "Unknown action risk level."}
        if tool.risk_level == "high" and self._settings.system.safe_mode:
            return {"status": "error", "message": "Safe mode blocks high-risk actions."}
        if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1 or not math.isfinite(confidence)):
            return {"status": "error", "message": "Invalid action confidence."}
        needs_confirmation = (
            tool.risk_level == "high"
            or tool.risk_level in policy.confirm_risk_levels
            or tool.risk_level in policy.preview_risk_levels
            or confidence is None or confidence < policy.auto_execute_threshold
        )
        if needs_confirmation and confirmed is not True:
            return {"status": "error", "message": "Explicit action confirmation required."}
        error = self._validate_parameters(tool, parameters)
        if error:
            return {"status": "error", "message": error}

        start_time = time.perf_counter()
        logger.info("Executing action '%s'", intent)
        
        try:
            # Handlers can return a string message or a dict with 'message' and 'reverse_operation'
            result = tool.handler(deepcopy(parameters))
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            
            if isinstance(result, dict) and result.get("status") == "error":
                raise ValueError(result.get("message", "Action failed."))
            if isinstance(result, dict):
                result_msg = result.get("message", "Action executed successfully.")
                reverse_op = result.get("reverse_operation", None)
            else:
                result_msg = str(result)
                reverse_op = None

            logger.info(f"Action '{intent}' completed successfully: {result_msg}")
            
            undo_intent = reverse_op.get("intent") if reverse_op else None
            undo_parameters = reverse_op.get("parameters") if reverse_op else None
            reversible = bool(reverse_op)

            self._log_and_emit(
                tool_name=intent,
                parameters=parameters,
                status="success",
                message=result_msg,
                confidence=confidence,
                user_message=user_message,
                duration_ms=duration_ms,
                undo_intent=undo_intent,
                undo_parameters=undo_parameters,
                reversible=reversible,
                action_source=action_source,
                trigger_type=trigger_type,
                trigger_context=trigger_context
            )
            return {"status": "success", "message": result_msg}
            
        except Exception as e:
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            error_msg = f"Execution failed: {str(e)}"
            logger.exception(f"Error executing action '{intent}': {e}")
            
            self._log_and_emit(
                tool_name=intent,
                parameters=parameters,
                status="error",
                message=error_msg,
                confidence=confidence,
                user_message=user_message,
                duration_ms=duration_ms,
                action_source=action_source,
                trigger_type=trigger_type,
                trigger_context=trigger_context
            )
            return {"status": "error", "message": error_msg}

    @staticmethod
    def _validate_parameters(tool, parameters):
        if not isinstance(parameters, dict):
            return "Action parameters must be an object."
        types = {"string": str, "boolean": bool, "array": list, "object": dict}
        for parameter in tool.parameters:
            value = parameters.get(parameter.name)
            if value is None:
                if parameter.required:
                    return f"Missing required parameter: {parameter.name}"
                continue
            if parameter.type == "number":
                valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                         and -1e308 <= value <= 1e308 and math.isfinite(value))
            else:
                expected = types.get(parameter.type)
                valid = expected is not None and isinstance(value, expected)
            if not valid:
                return f"Invalid parameter type: {parameter.name}"
            if parameter.required and isinstance(value, str) and not value.strip():
                return f"Empty required parameter: {parameter.name}"
            if parameter.enum is not None and value not in parameter.enum:
                return f"Invalid parameter choice: {parameter.name}"
        known = {parameter.name for parameter in tool.parameters}
        if set(parameters) - known:
            return "Unknown action parameters."
        return None

    def _log_and_emit(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        status: str,
        message: str,
        confidence: Optional[float],
        user_message: Optional[str],
        duration_ms: int,
        undo_intent: Optional[str] = None,
        undo_parameters: Optional[dict] = None,
        reversible: bool = False,
        action_source: str = "user",
        trigger_type: str = "explicit_request",
        trigger_context: Optional[dict] = None
    ) -> None:
        """Helper to log to DB and emit an event."""
        # 1. Log to DB
        try:
            self._db.log_action(
                tool_name=tool_name,
                parameters=parameters,
                result_status=status,
                result_message=message,
                confidence=confidence,
                user_message=user_message,
                execution_time_ms=duration_ms,
                undo_intent=undo_intent,
                undo_parameters=undo_parameters,
                reversible=reversible,
                action_source=action_source,
                trigger_type=trigger_type,
                trigger_context=trigger_context
            )
        except Exception as e:
            logger.error(f"Failed to log action to database: {e}")

        # 2. Emit event
        event_name = "action_executed" if status == "success" else "action_failed"
        self._event_bus.emit_simple(
            event_name=event_name,
            payload={
                "tool_name": tool_name,
                "parameters": parameters,
                "status": status,
                "message": message,
                "duration_ms": duration_ms
            }
        )
