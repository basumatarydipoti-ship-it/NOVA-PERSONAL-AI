"""PostgreSQL-backed startup and migration smoke tests for CI."""
import os
import unittest

from sqlalchemy import inspect

from nova_core import routes


@unittest.skipIf(routes.engine is None, "DATABASE_URL is not configured.")
class PostgreSQLStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the actual production startup migration path twice. The
        # second pass checks that the schema changes are safe to repeat.
        routes.initialize_database()
        routes.initialize_database()

    def test_startup_created_agent_and_job_tables(self):
        names = set(inspect(routes.engine).get_table_names())
        for table in (
            "nova_agent_tasks",
            "nova_agent_task_steps",
            "nova_agent_execution_jobs",
            "nova_messages",
            "nova_memories",
        ):
            with self.subTest(table=table):
                self.assertIn(table, names)

    def test_durable_job_row_survives_session_boundary(self):
        db = routes.SessionLocal()
        job_id = None
        try:
            job = routes.AgentExecutionJob(
                task_id=987654321,
                owner_id="phase4-ci",
                status="cancelled",
                attempts=1,
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            job_id = job.id
        finally:
            db.close()

        verify_db = routes.SessionLocal()
        try:
            persisted = verify_db.get(routes.AgentExecutionJob, job_id)
            self.assertIsNotNone(persisted)
            self.assertEqual(persisted.owner_id, "phase4-ci")
            self.assertEqual(persisted.status, "cancelled")
            self.assertEqual(persisted.attempts, 1)
            verify_db.delete(persisted)
            verify_db.commit()
        finally:
            verify_db.close()


if __name__ == "__main__":
    unittest.main()
