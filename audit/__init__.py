"""
IA4 Enterprise LLM Task Auditor.

A small, honest pipeline that answers one question for a CTO:
  "For MY specific task, which open-weight model reliably returns correct JSON,
   and is it cheaper to self-host or to call a cloud API?"

Four meaningful steps, nothing more:
  1. generate_tests  - build a task-specific test set (Meta-LLM, with a built-in fallback)
  2. evaluate        - score format reliability + content correctness
  3. tco             - local-GPU vs cloud-API break-even
  4. report          - a plain, printable summary
"""
