Feature: Serving speech models

  # Speech-to-text models (Whisper) serve only through Lemonade, on its
  # whisper.cpp backend on the GPU; vLLM advertises chat only. A speech server
  # answers on its own route rather than chat's, so every surface that names an
  # endpoint names that route too.

  # The refusal is decided by the engine's own advertised tasks before the GPU
  # gate, so it gates every PR (ungated) and must not be masked by the no-GPU
  # message on the mock lane. The command it recommends is the one speech-02
  # runs on a GPU lane.
  @id:speech-to-text-model-refused-by-chat-only-engine
  Scenario: speech-01 - A speech-to-text model sent to a chat-only engine is refused with a working alternative
    When the user serves a speech-to-text model on an engine that only serves chat
    Then serving is refused because that engine cannot serve speech-to-text models
    And the user is told the command that serves it with Lemonade

  # The real thing: Lemonade's whisper.cpp backend on the GPU (ROCm, or Vulkan
  # where Lemonade reports ROCm unsupported; its CPU build is never selected,
  # which `only_a_cpu_backend_is_refused_rather_than_used` in
  # engines/lemonade/src/speech.rs proves).
  # Runs on the Lemonade GPU lanes. Whisper-Tiny keeps the download under 100 MB.
  @id:speech-to-text-model-prints-its-transcription-endpoint @requires-gpu @requires-engine:lemonade
  Scenario: speech-02 - A served speech-to-text model answers on the endpoint the CLI prints
    Given a managed runtime is active
    When the user serves a speech-to-text model with the engine the CLI recommended
    Then the CLI prints the speech-to-text endpoint of the served model
    And a recording sent to that endpoint is transcribed
    And the running service is listed as speech-to-text
    And the API docs command printed when it started opens the server's speech-to-text API docs

  # A chat client appends /chat/completions to a listed base URL, which a
  # speech-to-text server does not have; the list must also name the route it
  # does serve, and that URL must reach the registered server's route.
  @id:speech-to-text-server-listed-with-its-task
  Scenario: speech-03 - A running speech-to-text server is listed with its task and the endpoint it answers on
    Given a speech-to-text model is being served and registered with the CLI
    When the user lists running services
    Then the service is listed as speech-to-text with its transcription endpoint
    And the listed speech-to-text endpoint reaches that server's transcription route
