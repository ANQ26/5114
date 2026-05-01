import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4
from loguru import logger

from ai_scientist.config import settings


FORBIDDEN_MODULES = [
    'os', 'sys', 'subprocess', 'shutil', 'multiprocessing', 'threading',
    'socket', 'http.client', 'urllib', 'requests', 'ftplib',
    'pickle', 'marshal', 'shelve', 'dbm', 'sqlite3',
    'ctypes', 'cffi', 'winreg',
    'eval', 'exec', '__import__', 'compile',
]

FORBIDDEN_PATTERNS = [
    r'__import__\s*\(',
    r'eval\s*\(',
    r'exec\s*\(',
    r'compile\s*\(',
    r'open\s*\(\s*[\'\"][^\'\"]*(?:txt|csv|json|py|exe|bat|sh)',
    r'subprocess\.(?:Popen|run|call|check_output)',
    r'os\.(?:system|popen|exec|spawn)',
    r'shutil\.(?:rmtree|move|copy)',
]


@dataclass
class SandboxResult:
    success: bool
    output: str = ""
    error: str = ""
    execution_time: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    score: Optional[float] = None
    exception_type: Optional[str] = None


class CodeSandbox:
    def __init__(self,
                 timeout: int = 60,
                 max_memory_mb: int = 1024,
                 work_dir: Optional[str] = None):
        self.timeout = timeout or settings.SANDBOX_TIMEOUT
        self.max_memory_mb = max_memory_mb or settings.SANDBOX_MAX_MEMORY_MB
        self.work_dir = work_dir or tempfile.mkdtemp(prefix="ai_scientist_sandbox_")
        
        os.makedirs(self.work_dir, exist_ok=True)
        logger.info(f"Sandbox initialized with work_dir: {self.work_dir}")
    
    def execute(self, 
                code: str,
                data: Optional[Dict[str, Any]] = None,
                expected_interface: Optional[str] = None) -> SandboxResult:
        start_time = time.time()
        script_path = None
        result_file = None
        
        try:
            script_path = os.path.join(self.work_dir, f"script_{uuid4().hex[:8]}.py")
            result_file = os.path.join(self.work_dir, f"result_{uuid4().hex[:8]}.json")
            
            wrapped_code = self._wrap_code(code, result_file, expected_interface)
            
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(wrapped_code)
            
            logger.debug(f"Executing script: {script_path}")
            
            exec_result = self._run_subprocess(script_path)
            
            execution_time = time.time() - start_time
            
            result = self._parse_result(exec_result, result_file)
            result.execution_time = execution_time
            
            if result.success:
                logger.info(f"Sandbox execution succeeded in {execution_time:.2f}s, score: {result.score}")
            else:
                logger.warning(f"Sandbox execution failed: {result.error[:200] if result.error else 'Unknown error'}")
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Sandbox error: {e}")
            return SandboxResult(
                success=False,
                error=str(e),
                execution_time=execution_time,
                exception_type=type(e).__name__
            )
        finally:
            if script_path and os.path.exists(script_path):
                try:
                    os.remove(script_path)
                except:
                    pass
            if result_file and os.path.exists(result_file):
                try:
                    os.remove(result_file)
                except:
                    pass
    
    def _wrap_code(self, 
                   code: str,
                   result_file: str,
                   expected_interface: Optional[str] = None) -> str:
        wrapper = f"""
import json
import sys
import traceback
import time
from datetime import datetime

RESULT_FILE = r"{result_file}"

def save_result(success, score=None, metrics=None, error=None):
    result = {{
        "success": success,
        "score": score,
        "metrics": metrics or {{}},
        "error": error,
        "timestamp": datetime.now().isoformat()
    }}
    try:
        with open(RESULT_FILE, 'w', encoding='utf-8') as f:
            json.dump(result, f)
    except Exception as e:
        print(f"Failed to save result: {{e}}", file=sys.stderr)

try:
    start_time = time.time()
    
{self._indent_code(code, 4)}
    
    if 'run_experiment' in dir():
        print("Running run_experiment()...")
        result = run_experiment()
        
        if isinstance(result, dict):
            score = result.get('score', result.get('accuracy', result.get('fitness', 0.0)))
            metrics = {{k: v for k, v in result.items() if k != 'score'}}
            save_result(True, score=float(score) if score is not None else 0.0, metrics=metrics)
        elif isinstance(result, (int, float)):
            save_result(True, score=float(result), metrics={{}})
        else:
            save_result(True, score=0.0, metrics={{"raw_result": str(result)}})
    
    elif 'main' in dir():
        print("Running main()...")
        result = main()
        if isinstance(result, dict):
            score = result.get('score', 0.0)
            metrics = {{k: v for k, v in result.items() if k != 'score'}}
            save_result(True, score=float(score) if score is not None else 0.0, metrics=metrics)
        elif isinstance(result, (int, float)):
            save_result(True, score=float(result), metrics={{}})
        else:
            save_result(True, score=0.0, metrics={{"raw_result": str(result)}})
    
    else:
        save_result(False, error="No run_experiment() or main() function found")
        
except Exception as e:
    error_msg = f"{{type(e).__name__}}: {{str(e)}}"
    tb = traceback.format_exc()
    print(error_msg, file=sys.stderr)
    print(tb, file=sys.stderr)
    save_result(False, error=error_msg + "\\n" + tb)
"""
        return wrapper
    
    def _indent_code(self, code: str, indent: int) -> str:
        spaces = ' ' * indent
        lines = code.split('\n')
        indented = [spaces + line if line.strip() else line for line in lines]
        return '\n'.join(indented)
    
    def _run_subprocess(self, script_path: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        
        cmd = [sys.executable, script_path]
        
        if platform.system() == 'Windows':
            creationflags = subprocess.CREATE_NO_WINDOW
        else:
            creationflags = 0
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                cwd=self.work_dir,
                creationflags=creationflags
            )
            return result
        except subprocess.TimeoutExpired:
            logger.warning(f"Script timed out after {self.timeout}s")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=-1,
                stdout="",
                stderr=f"Timeout: Execution exceeded {self.timeout} seconds"
            )
    
    def _parse_result(self, 
                      exec_result: subprocess.CompletedProcess,
                      result_file: str) -> SandboxResult:
        output = exec_result.stdout
        error = exec_result.stderr
        returncode = exec_result.returncode
        
        result = SandboxResult(
            success=False,
            output=output,
            error=error
        )
        
        if os.path.exists(result_file):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    file_result = json.load(f)
                
                result.success = file_result.get('success', False)
                result.score = file_result.get('score')
                result.metrics = file_result.get('metrics', {})
                if file_result.get('error'):
                    result.error = file_result['error']
                
            except Exception as e:
                logger.error(f"Failed to parse result file: {e}")
        
        if returncode == 0 and result.error:
            if "Timeout" in result.error or result.score is None:
                result.success = False
            else:
                pass
        
        return result
    
    def cleanup(self):
        import shutil
        try:
            if os.path.exists(self.work_dir):
                shutil.rmtree(self.work_dir)
                logger.info(f"Sandbox cleaned up: {self.work_dir}")
        except Exception as e:
            logger.warning(f"Failed to cleanup sandbox: {e}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False


class SecureSandbox(CodeSandbox):
    def __init__(self,
                 timeout: int = 60,
                 max_memory_mb: int = 1024,
                 work_dir: Optional[str] = None,
                 enable_security_checks: bool = True):
        super().__init__(timeout, max_memory_mb, work_dir)
        self.enable_security_checks = enable_security_checks
    
    def execute(self,
                code: str,
                data: Optional[Dict[str, Any]] = None,
                expected_interface: Optional[str] = None) -> SandboxResult:
        if self.enable_security_checks:
            security_issues = self._check_security(code)
            if security_issues:
                logger.warning(f"Security check failed: {security_issues}")
                return SandboxResult(
                    success=False,
                    error=f"Security check failed: {', '.join(security_issues)}",
                    execution_time=0.0,
                    exception_type="SecurityException"
                )
        
        return super().execute(code, data, expected_interface)
    
    def _check_security(self, code: str) -> List[str]:
        import re
        issues = []
        
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, code):
                issues.append(f"Forbidden pattern: {pattern[:30]}...")
        
        lines = code.split('\n')
        for i, line in enumerate(lines, 1):
            if 'import' in line:
                for forbidden in FORBIDDEN_MODULES:
                    if re.search(rf'\b{re.escape(forbidden)}\b', line):
                        if not line.strip().startswith('#'):
                            issues.append(f"Line {i}: Forbidden module '{forbidden}'")
        
        return issues


def create_sandbox(secure: bool = True, **kwargs) -> CodeSandbox:
    if secure:
        return SecureSandbox(**kwargs)
    return CodeSandbox(**kwargs)
