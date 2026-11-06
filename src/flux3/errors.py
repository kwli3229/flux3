from __future__ import annotations


class Flux3Error(Exception):
    def __init__(
        self,
        message: str,
        *,
        type: str,
        param: str | None = None,
        status_code: int,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.type = type
        self.param = param
        self.status_code = status_code


class InvalidRequestError(Flux3Error):
    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(
            message,
            type="invalid_request_error",
            param=param,
            status_code=400,
        )


class ServerError(Flux3Error):
    def __init__(self, message: str, *, status_code: int = 500) -> None:
        super().__init__(
            message,
            type="server_error",
            param=None,
            status_code=status_code,
        )


class RateLimitError(Flux3Error):
    def __init__(self, message: str = "queue is full") -> None:
        super().__init__(
            message,
            type="rate_limit_error",
            param=None,
            status_code=429,
        )


def error_body(exc: Flux3Error) -> dict:
    return {
        "error": {
            "message": exc.message,
            "type": exc.type,
            "param": exc.param,
            "code": None,
        }
    }
