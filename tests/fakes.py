"""Test doubles for other services' clients."""


class FakeLLMClient:
    """Stands in for askncu_core.clients.llm.LLMClient. By default it reports Gemini as
    not configured and fails loudly if a test tries to chat or transcribe."""

    def __init__(self, info=None, transcribe=None):
        self._info = info if info is not None else {"ocr_model": None, "providers": []}
        self._transcribe = transcribe

    def info(self):
        if isinstance(self._info, Exception):
            raise self._info
        return self._info

    def transcribe(self, png, prompt):
        if self._transcribe is None:
            raise AssertionError("tests must not call the real llm service")
        return self._transcribe(png, prompt)

    def stream_chat(self, messages):
        raise AssertionError("tests must not call the real llm service")


class FakeSearchClient:
    """Default search client in tests: any use fails loudly (use the `store` fixture for a
    working in-process search service)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real search service ({name})")

        return refuse


class FakeDocumentsClient:
    """Default documents client in tests: any use fails loudly (the contract tests wire the
    real client to the real documents app in process)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real documents service ({name})")

        return refuse


class FakeChatClient:
    """Default chat client in tests: any use fails loudly (the contract tests wire the real
    client to the real chat app in process)."""

    def __getattr__(self, name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"tests must not call the real chat service ({name})")

        return refuse
