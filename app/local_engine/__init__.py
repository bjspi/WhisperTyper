"""Local transcription engine: Whisper on this computer, behind an OpenAI-compatible HTTP endpoint.

The engine runs as a child process (Python module or Windows helper) supervised by
``supervisor.Supervisor``. The modules the app imports (catalog, availability, launch, supervisor) need
neither Qt nor the optional engine packages; those are imported by the child process only.
"""
