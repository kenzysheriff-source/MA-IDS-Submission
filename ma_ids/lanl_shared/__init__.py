"""LANL shared-scenario evaluation (research question: same attack, several agents).

All agents observe the SAME enterprise network over the SAME time period
(LANL "Comprehensive, Multi-Source Cyber-Security Events", cyber1):

* Traffic Monitor     <- flows.txt, aggregated per (hour, host)
* Behaviour Analyst   <- auth.txt, aggregated per (hour, source user)
* Lateral Movement    <- auth.txt, aggregated per (hour, source computer)

Ground truth comes only from redteam.txt. Privilege Escalation and File
Integrity have no LANL modality (no syscall traces, no file events) and are
reported as NO_SOURCE rather than given invented inputs.
"""
