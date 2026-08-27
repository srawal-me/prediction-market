"""
CodeExecutor - AI Life's ability to write and run Python code.
Sandboxed execution for testing hypotheses, data analysis, strategy prototyping.
"""
import os
import json
import subprocess
import tempfile
import sys
import signal
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecutionResult:
    """Result of code execution."""
    success: bool
    stdout: str
    stderr: str
    returncode: int
    execution_time_ms: float
    error: str = ""


class CodeExecutor:
    """
    Safely executes Python code in a subprocess with timeout.
    Used for data analysis, strategy prototyping, hypothesis testing.
    """

    def __init__(
        self,
        timeout: int = 30,
        memory_limit_mb: int = 512,
        allowed_imports: list = None,
        working_dir: str = None,
    ):
        self.timeout = timeout
        self.memory_limit_mb = memory_limit_mb
        self.allowed_imports = allowed_imports or [
            "json", "math", "statistics", "random", "datetime", "time",
            "collections", "itertools", "functools", "decimal", "fractions",
            "numpy", "pandas", "scipy", "sklearn", "requests",
        ]
        self.working_dir = working_dir or os.path.join(os.path.dirname(__file__), "..", "sandbox")
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)

    def execute(self, code: str, env_vars: Dict = None) -> ExecutionResult:
        """Execute Python code and return result."""
        # Write code to temp file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir=self.working_dir) as f:
            f.write(code)
            temp_path = f.name

        # Prepare environment
        env = os.environ.copy()
        env.update(env_vars or {})
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(__file__)) + ":" + env.get("PYTHONPATH", "")

        start = time.time()
        try:
            # Run with resource limits (Linux only)
            if sys.platform != "win32":
                import resource
                # Limit memory
                mem_bytes = self.memory_limit_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                # Limit CPU time
                resource.setrlimit(resource.RLIMIT_CPU, (self.timeout, self.timeout))

            proc = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                cwd=self.working_dir,
                preexec_fn=os.setsid if sys.platform != "win32" else None,
            )

            elapsed = (time.time() - start) * 1000

            return ExecutionResult(
                success=proc.returncode == 0,
                stdout=proc.stdout,
                stderr=proc.stderr,
                returncode=proc.returncode,
                execution_time_ms=elapsed,
            )

        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                returncode=-1,
                execution_time_ms=self.timeout * 1000,
                error=f"Timeout after {self.timeout}s",
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                returncode=-1,
                execution_time_ms=(time.time() - start) * 1000,
                error=str(e),
            )
        finally:
            try:
                os.unlink(temp_path)
            except:
                pass

    def execute_with_output(self, code: str, capture_vars: list = None) -> Dict:
        """
        Execute code and capture specific variable values.
        Appends code to print JSON of requested variables.
        """
        if capture_vars:
            capture_code = f"\nimport json\nprint('__CAPTURE__', json.dumps({{v: {v} for v in {capture_vars}}}))"
            code = code + capture_code

        result = self.execute(code)
        if result.success and "__CAPTURE__" in result.stdout:
            # Extract captured variables
            try:
                capture_line = [l for l in result.stdout.split('\n') if l.startswith('__CAPTURE__')][0]
                captured = json.loads(capture_line.replace('__CAPTURE__ ', ''))
                result.captured = captured
            except:
                pass

        return {
            "success": result.success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "execution_time_ms": result.execution_time_ms,
            "error": result.error,
            "captured": result.captured if hasattr(result, 'captured') else None,
        }

    def validate_syntax(self, code: str) -> Dict:
        """Validate Python syntax without executing."""
        try:
            compile(code, '<string>', 'exec')
            return {"valid": True}
        except SyntaxError as e:
            return {"valid": False, "error": f"Syntax error at line {e.lineno}: {e.msg}"}
        except Exception as e:
            return {"valid": False, "error": str(e)}


# Tool functions
def execute_code(code: str, capture_vars: list = None) -> Dict:
    """Execute Python code in sandbox."""
    executor = CodeExecutor()
    return executor.execute_with_output(code, capture_vars)


def validate_code(code: str) -> Dict:
    """Validate Python code syntax."""
    executor = CodeExecutor()
    return executor.validate_syntax(code)


def get_code_executor_tools() -> List[Dict]:
    return [
        {
            "name": "execute_code",
            "description": "Execute Python code in a sandboxed environment. Can capture variable values by specifying capture_vars.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"},
                    "capture_vars": {"type": "array", "items": {"type": "string"}, "description": "Variable names to capture and return"},
                },
                "required": ["code"],
            },
        },
        {
            "name": "validate_code",
            "description": "Validate Python code syntax without executing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to validate"},
                },
                "required": ["code"],
            },
        },
    ]