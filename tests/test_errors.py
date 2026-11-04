from flux3.errors import InvalidRequestError, ServerError, error_body


def test_invalid_request_envelope_sets_param():
    err = InvalidRequestError("n must be 1", param="n")
    assert error_body(err) == {
        "error": {
            "message": "n must be 1",
            "type": "invalid_request_error",
            "param": "n",
            "code": None,
        }
    }
    assert err.status_code == 400


def test_server_error_defaults_to_500():
    err = ServerError("pipeline crashed")
    body = error_body(err)
    assert body["error"]["type"] == "server_error"
    assert err.status_code == 500


def test_loading_error_is_503():
    err = ServerError("model is still loading", status_code=503)
    assert err.status_code == 503
    assert error_body(err)["error"]["type"] == "server_error"
