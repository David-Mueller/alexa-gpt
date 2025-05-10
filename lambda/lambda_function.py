from ask_sdk_core.dispatch_components import AbstractExceptionHandler
from ask_sdk_core.dispatch_components import AbstractRequestHandler
from ask_sdk_core.skill_builder import SkillBuilder
from ask_sdk_core.handler_input import HandlerInput
from ask_sdk_model import Response
import ask_sdk_core.utils as ask_utils
import requests
import logging
import json
from config import api_key
from openai import OpenAI
import re

client = OpenAI(api_key=api_key)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class LaunchRequestHandler(AbstractRequestHandler):
    """Handler for Skill Launch."""
    def can_handle(self, handler_input):
        # type: (HandlerInput) -> bool

        return ask_utils.is_request_type("LaunchRequest")(handler_input)

    def handle(self, handler_input):
        # type: (HandlerInput) -> Response
        # speak_output = "Okay, ich bin jetzt schlau."
        session_attr = handler_input.attributes_manager.session_attributes
        session_attr["chat_history"] = []

        return (
            handler_input.response_builder
                .speak("<speak>Okay, <amazon:emotion name=\"excited\" intensity=\"medium\">Ich bin jetzt schlau!</amazon:emotion></speak>")
                .ask("<speak><amazon:effect name=\"whispered\">Du bist dran.</amazon:effect></speak>")
                .response
        )

class GptQueryIntentHandler(AbstractRequestHandler):
    """Handler for Gpt Query Intent."""
    def can_handle(self, handler_input):
        # type: (HandlerInput) -> bool
        return ask_utils.is_intent_name("GptQueryIntent")(handler_input)

    def handle(self, handler_input):
        # type: (HandlerInput) -> Response
        query = handler_input.request_envelope.request.intent.slots["query"].value

        session_attr = handler_input.attributes_manager.session_attributes
        if "chat_history" not in session_attr:
            session_attr["chat_history"] = []
        response = generate_gpt_response(session_attr["chat_history"], query)
        session_attr["chat_history"].append((query, response))

        return (
                handler_input.response_builder
                    .speak(response)
                    .ask("Du bist dran.")
                    .response
            )

class CatchAllExceptionHandler(AbstractExceptionHandler):
    """Generic error handling to capture any syntax or routing errors."""
    def can_handle(self, handler_input, exception):
        # type: (HandlerInput, Exception) -> bool
        return True

    def handle(self, handler_input, exception):
        # type: (HandlerInput, Exception) -> Response
        logger.error(exception, exc_info=True)

        speak_output = "Sorry, da ist was schief gegangen. Versuch es noch einmal!"

        return (
            handler_input.response_builder
                .speak(speak_output)
                .ask(speak_output)
                .response
        )

class CancelOrStopIntentHandler(AbstractRequestHandler):
    """Single handler for Cancel and Stop Intent."""
    def can_handle(self, handler_input):
        # type: (HandlerInput) -> bool
        return (ask_utils.is_intent_name("AMAZON.CancelIntent")(handler_input) or
                ask_utils.is_intent_name("AMAZON.StopIntent")(handler_input))

    def handle(self, handler_input):
        # type: (HandlerInput) -> Response
        speak_output = "<speak><amazon:effect name=\"whispered\">Und tschüss!</amazon:effect></speak>"

        return (
            handler_input.response_builder
                .speak(speak_output)
                .response
        )

def generate_gpt_response(chat_history, new_question):
    """Generates a GPT response to a new question using the OpenAI Responses API with web_search tool support"""
    # Prepare the input for the Responses API
    input_blocks = []
    # Always add the system message as the first input block
    input_blocks.append({
        "role": "system",
        "content": (
            "You are a helpful assistant. Answer in 50 words or less. "
            "Answer in German, if possible. Your output is used as an Alexa response (spoken). "
            "You can use the web_search_preview tool to get the latest information. "
            "NEVER include URLs, markdown, emojis, or any content that is not suitable to be spoken by Alexa. "
            "Respond ONLY with plain, natural spoken language. "
            "If the user asks for a quiz, start a multiple-choice quiz with 3 options each - one question after another one by one. Topics could be: "
            "- Geography (for a 10 year old) "
            "- Science (for a 10 year old) "
            "- Math (for a 6 year old) "
            "- Soccer / Fußball "
            "- Language (for a 10 year old) "
            "Do not start a quiz if not asked for. "
            "Whatever you respond, do not use URLs, markdown, or emojis in your response, even after using the web_search tool. "
        )
    })
    for question, answer in chat_history[-10:]:
        input_blocks.append({"role": "user", "content": question})
        input_blocks.append({"role": "assistant", "content": answer})
    input_blocks.append({"role": "user", "content": new_question})

    try:
        response = client.responses.create(
            model="gpt-5.2",
            input=input_blocks,
            tools=[{ "type": "web_search" }],
            reasoning={"effort": "none"},
            max_output_tokens=120
        )
        output_text = None
        for block in response.output:
            if getattr(block, 'type', None) == 'message' and hasattr(block, 'content') and block.content:
                for c in block.content:
                    if getattr(c, 'type', None) == 'output_text' and hasattr(c, 'text'):
                        output_text = c.text
                        break
            if output_text:
                break
        if not output_text:
            output_text = "(No response)"
        # Print original response text
        # print(f"Original response text: {output_text}")
        # Post-processing: Remove URLs, markdown, emojis, and unspeakable content from output_text
        # Remove URLs (robust: entfernt auch URLs mit Klammern, Parametern, etc.)
        output_text = re.sub(r'https?://[\w\-\.~:/?#\[\]@!$&\'()*+,;=%]+', '', output_text)
        # Remove common emoji unicode ranges
        output_text = re.sub(r'[\U0001F600-\U0001F64F]', '', output_text)  # emoticons
        output_text = re.sub(r'[\U0001F300-\U0001F5FF]', '', output_text)  # symbols & pictographs
        output_text = re.sub(r'[\U0001F680-\U0001F6FF]', '', output_text)  # transport & map symbols
        output_text = re.sub(r'[\U0001F1E0-\U0001F1FF]', '', output_text)  # flags
        # Remove any remaining non-speakable characters (keep basic punctuation, German chars, and bullet points)
        output_text = re.sub(r'[^\w\s,.!?äöüÄÖÜß•\-\*]', '', output_text)
        # Remove bracketed content (e.g., citations, markdown links)
        output_text = re.sub(r'\[[^\]]*\]', '', output_text)  # Remove [bracketed]
        output_text = re.sub(r'\([^\)]*\)', '', output_text)  # Remove (parenthesized)
        output_text = re.sub(r'\{[^\}]*\}', '', output_text)  # Remove {braced}
        # Remove extra whitespace but preserve line breaks for bullet points
        output_text = re.sub(r'[ \t]+', ' ', output_text)
        output_text = re.sub(r' *\n *', '\n', output_text)
        # Remove domain-like structures
        output_text = re.sub(r'\b(?:[a-z]+\.)+[a-z]{2,}\b', '', output_text)

        output_text = output_text.strip()
        return output_text
    except Exception as e:
        return f"Ups, es gab leider einen Fehler: {str(e)}"

sb = SkillBuilder()

sb.add_request_handler(LaunchRequestHandler())
sb.add_request_handler(GptQueryIntentHandler())
sb.add_request_handler(CancelOrStopIntentHandler())
sb.add_exception_handler(CatchAllExceptionHandler())

lambda_handler = sb.lambda_handler()