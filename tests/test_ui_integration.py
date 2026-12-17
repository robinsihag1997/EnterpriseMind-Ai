"""Real-model Streamlit AppTest over the published index (opt-in: pytest -m requires_models).

Uses the real ApplicationServices from config.yaml and a development-set question. It
checks wiring and safety properties, not answer quality.
"""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from enterprisemind.core.config import load_index_settings
from enterprisemind.storage.vector.index_reader import inspect_index
from enterprisemind.services.factory import build_application_services
from enterprisemind.ui.state import STATE_KEY
import ui_fakes
from fakes import ROOT

pytestmark = [pytest.mark.integration, pytest.mark.requires_models]
CONFIG = ROOT / "config.yaml"


def test_real_services_answer_a_development_question_through_the_page(tmp_path: Path) -> None:
    st.cache_resource.clear()
    index_settings = load_index_settings(CONFIG)
    before = inspect_index(index_settings)
    with build_application_services(CONFIG) as services:
        ui_fakes.install(services)
        app = AppTest.from_file(str(ui_fakes.SCRIPT), default_timeout=300)
        app.run()
        assert app.sidebar.metric[0].value == str(before["generations"][0]["documents"])
        app.chat_input[0].set_value("What is the minimum password length and is MFA mandatory?").run()
        assert not app.exception
        exchange = app.session_state[STATE_KEY].exchanges[0]
        result = exchange.result
        assert result.status in ("answered", "insufficient_evidence", "validation_failed")
        assert result.answer.generation_id == before["active_generation_id"]
        for citation in result.answer.citations:
            assert citation.source.generation_id == before["active_generation_id"]
        app.toggle(key="show_diagnostics").set_value(True).run()  # rerun must not call the model again
        assert len(app.session_state[STATE_KEY].exchanges) == 1
    st.cache_resource.clear()
    assert inspect_index(index_settings) == before
