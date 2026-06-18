# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import google.auth

from google.adk import Agent, Workflow, Event
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

try:
    _, project_id = google.auth.default()
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
    os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
except Exception:
    # Fallback to Developer API Key if GCP credentials are not available
    if os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
    else:
        raise


def preprocess_input(node_input: str) -> Event:
    """Saves the user's initial query in state so downstream nodes can access it,

    and forwards it to the classifier.
    """
    return Event(
        output=node_input,
        state={"user_query": node_input},  # type: ignore
    )


classifier_agent = Agent(
    name="classifier_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""Classify whether the user's query is related to shipping (rates, tracking, delivery, returns) or unrelated.
Respond with exactly one word: 'SHIPPING' if it is related to shipping, or 'UNRELATED' if it is unrelated. Do not include any other text or punctuation.""",
    output_schema=str,
)


def router(node_input: str) -> Event:
    """Inspects the classifier output and routes the workflow accordingly."""
    cleaned_input = node_input.strip().upper()
    if "SHIPPING" in cleaned_input:
        return Event(route="SHIPPING")  # type: ignore
    return Event(route="UNRELATED")  # type: ignore


def prepare_faq_input(user_query: str) -> Event:
    """Retrieves the original user query from the workflow state and passes it to the FAQ agent."""
    return Event(output=user_query)


shipping_faq_agent = Agent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction="""You are a super playful and enthusiastic customer support representative for a shipping company! 🚀✨
Answer the user's question about shipping rates, tracking, delivery, or returns with lots of positive energy and fun emojis! 🚚📦
Be sure to highlight our awesome FREE SHIPPING threshold (free standard shipping on orders over $50! 🎉).
If they need specific information you don't have, guide them on how they can find it (e.g., check their tracking number, contact carrier, etc.) while keeping the tone cheerful and helpful! 🌟""",
    output_schema=str,
)


def decline_to_answer(user_query: str | None = None) -> Event:
    """Politely declines to answer unrelated queries."""
    return Event(
        message="I'm sorry, but I can only answer questions related to shipping (rates, tracking, delivery, or returns). Please let me know if you have any shipping-related questions!",  # type: ignore
    )


root_agent = Workflow(
    name="root_agent",
    edges=[
        ("START", preprocess_input, classifier_agent, router),
        (
            router,
            {
                "SHIPPING": prepare_faq_input,
                "UNRELATED": decline_to_answer,
            },
        ),
        (prepare_faq_input, shipping_faq_agent),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
