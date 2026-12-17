"""AppTest entry point mirroring app.py, with offline services from ui_fakes."""

import streamlit as st

import ui_fakes
from enterprisemind.ui.screens.assistant import run_app


@st.cache_resource
def load_services():
    ui_fakes.LOAD_COUNT += 1
    return ui_fakes.CURRENT


run_app(load_services)
