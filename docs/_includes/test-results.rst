.. tip::

  If errors prevent tests from starting, CVS prints a message with a suggested fix in the console.

.. image:: /images/install.png
   :alt: CVS console output showing an install suite run confirming tool binaries are present on each cluster node

Install suites run the tool installation commands on each node and confirm the
binary is on the expected path.

.. image:: /images/success.png
   :alt: CVS console output showing all tests passed with per-step timing and a pytest summary line and HTML report path

All tests passed. The console shows per-step timing and ends with the pytest
summary line and an HTML report path.

.. image:: /images/failed.png
   :alt: CVS console output showing one or more test failures with a short test summary listing each failing test, its parametrization, and the failed assertion

One or more tests failed. The short test summary lists each failing test with
the parametrization that triggered it and the assertion that failed.

.. image:: /images/stop.png
   :alt: CVS console output showing a KeyboardInterrupt traceback and a partial HTML report path after the run was interrupted

The run was interrupted with **Ctrl** + **C**. CVS prints the ``KeyboardInterrupt``
traceback and generates a partial HTML report for the tests that completed.
