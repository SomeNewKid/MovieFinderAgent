"""Command-line interface for Movie Finder Agent."""

from __future__ import annotations

import sys

from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.agents.requirement.requirements.conditional import (
    ConditionalRequirement,
)
from beeai_framework.backend import ChatModel
from beeai_framework.errors import FrameworkError
from beeai_framework.tools.think import ThinkTool

from movie_finder_agent.retrieval import find_best_matching_movie
from movie_finder_agent.vector_store_creation import ensure_vector_store


async def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface."""
    prompt = _get_prompt(argv)
    if not prompt:
        example = "In what movie does a slacker get involved in a kidnapping?"
        raise SystemExit(f'Usage: python -m movie_finder_agent "{example}"')

    ensure_vector_store()

    model_name = "ollama:granite3.3:8b"

    agent = RequirementAgent(
        llm=ChatModel.from_name(model_name),
        tools=[ThinkTool(), find_best_matching_movie],
        requirements=[ConditionalRequirement(ThinkTool, force_at_step=1)],
        role="Movie Finder",
        instructions=(
            "Determine the main phrase in the user's query, omitting preamble. "
            "For example, if the user types "
            '"In what movie does a slacker get involved in a kidnapping?" '
            'then the main phrase would be "a slacker get involved in a kidnapping". '
            "Use the find_best_matching_movie tool to find the movie which best "
            "matches the main phrase in the user's query. "
            "If details of the movie are returned, use the details to answer the "
            "user's question. "
            "If details of the movie are not returned, let the user know that "
            "there was no movie matching the request."
        ),
    )

    try:
        expectation = "An answer to the user's movie query."
        response = await agent.run(prompt, expected_output=expectation)
        print(response.last_message.text)
    except FrameworkError as err:
        print(err.explain())
        return 1

    return 0


def _get_prompt(argv: list[str] | None = None) -> str:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        return ""

    return args[0]
