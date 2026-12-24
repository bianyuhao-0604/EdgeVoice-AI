import unittest

from PyQt6.QtCore import QCoreApplication

from frontend.workers import FunctionWorker


class FunctionWorkerTests(unittest.TestCase):
    def setUp(self):
        self.app = QCoreApplication.instance() or QCoreApplication([])

    def test_worker_emits_result(self):
        worker = FunctionWorker(lambda: {"answer": 1})
        results = []
        worker.result.connect(results.append)

        worker.start()
        self.assertTrue(worker.wait(2000))
        QCoreApplication.processEvents()

        self.assertEqual(results, [{"answer": 1}])

    def test_worker_emits_error(self):
        def fail():
            raise RuntimeError("API offline")

        worker = FunctionWorker(fail)
        errors = []
        worker.error.connect(errors.append)

        worker.start()
        self.assertTrue(worker.wait(2000))
        QCoreApplication.processEvents()

        self.assertEqual(errors, ["API offline"])


if __name__ == "__main__":
    unittest.main()
