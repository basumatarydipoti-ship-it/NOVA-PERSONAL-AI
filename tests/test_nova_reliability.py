"""Static reliability contracts for NOVA's API, agent safety, and frontend.

These tests deliberately avoid external credentials and a live database. They
protect the important source-level contracts in CI; live service and device
checks remain separate deployment tests.
"""
import ast
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ROUTES_PATH = ROOT / "nova_core" / "routes.py"
FRONTEND_PATH = ROOT / "nova_core" / "index.html"
APP_PATH = ROOT / "nova_core" / "app.py"


def _source(path):
    return path.read_text(encoding="utf-8")


def _route_functions(tree):
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            target = decorator.func
            if not (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "router"
            ):
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            path = decorator.args[0].value
            if isinstance(path, str):
                found[path] = node
    return found


class BackendSyntaxTests(unittest.TestCase):
    def test_all_backend_python_files_parse(self):
        files = sorted((ROOT / "nova_core").rglob("*.py"))
        self.assertTrue(files, "No backend Python files were found.")
        for path in files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                ast.parse(_source(path), filename=str(path))

    def test_fastapi_app_mounts_router_and_health(self):
        tree = ast.parse(_source(APP_PATH))
        source = _source(APP_PATH)
        self.assertIn("app.include_router(router)", source)
        self.assertIn('@app.get("/health")', source)
        self.assertTrue(any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "FastAPI"
            for n in ast.walk(tree)
        ))


class AgentReliabilityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = _source(ROUTES_PATH)
        cls.tree = ast.parse(cls.source, filename=str(ROUTES_PATH))
        cls.routes = _route_functions(cls.tree)
        cls.functions = {
            n.name: n for n in ast.walk(cls.tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

    def test_agent_job_table_has_durable_state_fields(self):
        match = re.search(
            r"class AgentExecutionJob\(Base\):(.*?)(?=\nclass |\Z)",
            self.source,
            re.S,
        )
        self.assertIsNotNone(match)
        body = match.group(1)
        for field in ("task_id", "owner_id", "status", "attempts",
                      "last_error", "created_at", "started_at", "completed_at"):
            with self.subTest(field=field):
                self.assertIn(field, body)

    def test_database_initialization_creates_schema_and_starts_worker(self):
        self.assertIn("Base.metadata.create_all(bind=engine)", self.source)
        self.assertIn("CREATE INDEX IF NOT EXISTS", self.source)
        self.assertIn("_start_agent_job_worker()", self.source)
        self.assertIn("ADD COLUMN IF NOT EXISTS", self.source)
        self.assertEqual(self.source.count('"DO $$ BEGIN "'), 3)
        self.assertEqual(self.source.count('"END IF; END $$;"'), 3)
        self.assertNotIn('"DO $ BEGIN "', self.source)

    def test_durable_worker_uses_database_lock_and_stale_job_recovery(self):
        worker = self.functions["_agent_job_worker_loop"]
        body = ast.unparse(worker)
        self.assertIn("with_for_update", body)
        self.assertIn("skip_locked=True", body)
        self.assertIn("stale_before", body)
        self.assertIn("AgentExecutionJob.status", body)
        self.assertIn("started_at", body)
        self.assertIn("completed_at", body)

    def test_background_worker_only_prepares_and_never_dispatches_tools(self):
        worker = self.functions["_run_agent_step_in_background"]
        called = {
            n.func.id if isinstance(n.func, ast.Name)
            else n.func.attr if isinstance(n.func, ast.Attribute)
            else ""
            for n in ast.walk(worker) if isinstance(n, ast.Call)
        }
        self.assertIn("prepare_agent_step_action", called)
        self.assertNotIn("execute_approved_agent_action", called)
        self.assertNotIn("agent_google_drive_search", called)

    def test_all_phase_four_agent_routes_exist(self):
        required = (
            "/agent/tasks",
            "/agent/tasks/{task_id}/approve",
            "/agent/tasks/{task_id}/progress",
            "/agent/tasks/{task_id}/run-next-background",
            "/agent/tasks/{task_id}/steps/{step_id}/approve-action",
            "/agent/jobs",
            "/agent/jobs/{job_id}/cancel",
            "/agent/jobs/{job_id}/retry",
            "/agent/tasks/{task_id}/steps/{step_id}/verify",
            "/agent/tasks/{task_id}/steps/{step_id}/execute-approved-action",
        )
        for path in required:
            with self.subTest(path=path):
                self.assertIn(path, self.routes)

    def test_sensitive_agent_routes_are_session_protected(self):
        required = (
            "/agent/tasks/{task_id}/run-next-background",
            "/agent/jobs",
            "/agent/jobs/{job_id}/cancel",
            "/agent/jobs/{job_id}/retry",
            "/agent/tasks/{task_id}/steps/{step_id}/verify",
            "/agent/tasks/{task_id}/steps/{step_id}/execute-approved-action",
        )
        for path in required:
            fn = self.routes[path]
            args = fn.args
            names = [a.arg for a in args.args]
            self.assertIn("owner_id", names, path)
            owner_arg = args.args[names.index("owner_id")]
            default_index = names.index("owner_id") - (
                len(args.args) - len(args.defaults)
            )
            self.assertGreaterEqual(default_index, 0, path)
            default = args.defaults[default_index]
            self.assertIsInstance(default, ast.Call, path)
            self.assertIsInstance(default.func, ast.Name, path)
            self.assertEqual(default.func.id, "Depends", path)

    def test_exact_action_execution_requires_hash_approval_and_allowlist(self):
        fn = self.functions["execute_approved_agent_action"]
        body = ast.unparse(fn)
        for contract in (
            "hmac.compare_digest",
            "approved",
            "rejected",
            "executed",
            "_AGENT_EXECUTION_TOOL_CATALOG.get",
            "read_only",
            "ACTION_EXECUTING:",
        ):
            with self.subTest(contract=contract):
                self.assertIn(contract, body)

    def test_cancellation_and_retry_are_explicit_state_transitions(self):
        cancel = ast.unparse(self.functions["cancel_agent_execution_job"])
        retry = ast.unparse(self.functions["retry_agent_execution_job"])
        self.assertIn("cancel_requested", cancel)
        self.assertIn("cancelled", cancel)
        self.assertIn("failed", retry)
        self.assertIn("retry_job", retry)
        self.assertIn("owner_id", cancel)
        self.assertIn("owner_id", retry)


class FrontendAndAndroidContractTests(unittest.TestCase):
    def test_agent_ui_has_progress_approval_and_report_flows(self):
        source = _source(FRONTEND_PATH)
        required = (
            "/agent/tasks/",
            "/agent/jobs",
            "execute-approved-action",
            "proposal_hash",
            "Notification.requestPermission",
            "nova_agent_completion_reports",
            "setInterval",
        )
        for value in required:
            with self.subTest(value=value):
                self.assertIn(value, source)

    def test_inline_javascript_blocks_are_extractable(self):
        source = _source(FRONTEND_PATH)
        blocks = re.findall(
            r"<script(?:\s[^>]*)?>([\s\S]*?)</script>",
            source,
            flags=re.IGNORECASE,
        )
        self.assertTrue(blocks, "No script blocks found in frontend.")
        self.assertTrue(any(block.strip() for block in blocks))

    def test_android_build_workflow_is_present(self):
        workflow = ROOT / ".github" / "workflows" / "nova-android-build.yml"
        source = _source(workflow)
        self.assertIn(":app:assembleDebug", source)
        self.assertIn("upload-artifact", source)
        self.assertIn("nova-screen-control-debug", source)


if __name__ == "__main__":
    unittest.main()
