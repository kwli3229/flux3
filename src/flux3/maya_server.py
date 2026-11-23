"""Entry point for the pinned Maya Inkling server, run using Maya's Python environment."""

from pathlib import Path
import sys


def main() -> int:
    # supervisor.start_maya sets the checkout as cwd. Import its server after
    # placing it on the path, so Maya can also load its sibling packages.
    sys.path.insert(0, str(Path.cwd()))
    from serve import server

    convert = server.openai_to_messages

    def inkling_openai_to_messages(request, *, deepseek=False, glm_dsa=False):
        # At the pinned revision the legacy converter preserves call and
        # result IDs only with glm_dsa=True. Inkling's Jinja template needs
        # those IDs to recover the name of the function that produced a result.
        # FLUX3's request allowlist excludes the GLM-specific template kwargs.
        has_tool_history = any(
            message.get("role") == "tool" or message.get("tool_calls")
            for message in request.get("messages", [])
            if isinstance(message, dict)
        )
        return convert(request, deepseek=deepseek, glm_dsa=glm_dsa or has_tool_history)

    server.openai_to_messages = inkling_openai_to_messages
    return server.main()


if __name__ == "__main__":
    raise SystemExit(main())
