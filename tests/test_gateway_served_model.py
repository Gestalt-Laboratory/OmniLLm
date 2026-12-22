"""The local engine is asked for its running model by the id it reports, not by OmniLLm's label."""

from __future__ import annotations

import pytest

from backend.gateway.models import ActiveEngine, RouteError
from backend.gateway.routing import resolve_route

# Launched from a file: OmniLLm labels it with the file name, Strata serves it under its own id and rejects the
# file name as another catalog model ("is not loaded; currently serving ...").
LABEL = "Qwen3.8-Flash-Next-Uncensored-IQ3_XXS"
SERVED = "qwen3.8-flash-next-unsloth-custom-qwen3-8-flash-next-abliterated"
ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model=LABEL, api_key="k", engine="strata", served_model=SERVED)


@pytest.mark.parametrize("requested", ["omnillm", "activo", f"local/{LABEL}", LABEL])
def test_the_running_model_is_sent_by_its_served_id(requested: str) -> None:
    t = resolve_route(requested, confidential=False, backends=[], engine=ENGINE)
    assert (t.backend_id, t.upstream_model, t.privacy) == ("local", SERVED, "privado")


def test_another_local_name_goes_as_given() -> None:
    t = resolve_route("local/otro-modelo", confidential=False, backends=[], engine=ENGINE)
    assert t.upstream_model == "otro-modelo"


def test_without_a_served_id_the_label_is_sent() -> None:
    engine = ENGINE.model_copy(update={"served_model": ""})
    t = resolve_route("omnillm", confidential=False, backends=[], engine=engine)
    assert t.upstream_model == LABEL


def test_public_model_keeps_what_the_client_asked() -> None:
    t = resolve_route("omnillm", confidential=False, backends=[], engine=ENGINE)
    assert t.public_model == "omnillm"


def test_the_served_id_asked_as_a_plain_name_goes_local() -> None:
    t = resolve_route(SERVED, confidential=True, backends=[], engine=ENGINE)
    assert (t.backend_id, t.upstream_model, t.privacy) == ("local", SERVED, "privado")


def test_a_cloud_name_sent_upstream_makes_the_request_public() -> None:
    engine = ENGINE.model_copy(update={"served_model": "gpt-oss:120b-cloud"})
    t = resolve_route("omnillm", confidential=False, backends=[], engine=engine)
    assert (t.upstream_model, t.privacy) == ("gpt-oss:120b-cloud", "publico")
    with pytest.raises(RouteError) as e:
        resolve_route("omnillm", confidential=True, backends=[], engine=engine)
    assert e.value.status == 403
