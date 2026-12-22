import httpx
import time
import threading
import json

from core.config import settings


class LLMManager:

    def __init__(self):

        self.base_url = settings.OLLAMA_URL.rstrip("/")

        # ==================================
        # AVAILABLE MODELS
        # ==================================

        self.models = {
            "reasoning": "qwen3.5:4b",
            "coding": "qwen2.5-coder:7b",
            "explanation": "llama3.2:latest"
        }

        # ==================================
        # TASK-BASED MODEL SELECTION
        # ==================================

        self.preferences = {
            "general": [
                "llama3.2:latest",
                "qwen3.5:4b"
            ],
            "reasoning": [
                "qwen3.5:4b",
                "llama3.2:latest"
            ],
            "planning": [
                "llama3.2:latest",
                "qwen3.5:4b"
            ],
            "coding": [
                "qwen2.5-coder:7b",
                "qwen3.5:4b"
            ],
            "debugging": [
                "qwen2.5-coder:7b",
                "qwen3.5:4b"
            ],
            "explanation": [
                "llama3.2:latest",
                "qwen3.5:4b"
            ],
            "fast": [
                "llama3.2:latest",
                "qwen3.5:4b"
            ]
        }

        # ==================================
        # HTTP CLIENT
        # ==================================

        self.client = httpx.Client(
            timeout=httpx.Timeout(
                connect=3,
                read=120,
                write=15,
                pool=5
            ),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10
            )
        )

        # ==================================
        # INSTALLED MODEL CACHE
        # ==================================

        self.installed_cache = []
        self.cache_time = 0
        self.cache_duration = 60

        # ==================================
        # QUICK RESPONSES
        # ==================================

        self.quick_responses = {
            "hi": "Hi! 👋 What would you like to work on today?",
            "hello": "Hello! 😊 How can I help you?",
            "hey": "Hey! 👋 What's up?",
            "hii": "Hii! 😊 How are you doing?",

            "good morning": "Good morning! ☀️ Ready to get started?",
            "good afternoon": "Good afternoon! 😊 How can I help?",
            "good evening": "Good evening! 🌟 What's on your mind?",

            "how are you": "I'm doing great! 😊 Ready to help you.",
            "how are you doing": "I'm doing well! How about you?",
            "what's up": "Not much! I'm ready to help. What's happening?",
            "whats up": "Not much! I'm ready to help. What's happening?",
            "are you there": "Yes! I'm here. 😊",

            "who are you": (
                "I'm DatascienceAI Assistant, your AI companion "
                "for data science, machine learning and everyday questions."
            ),

            "what can you do": (
                "I can help with Python, data analysis, machine learning, "
                "datasets, model evaluation, coding and general questions."
            ),

            "tell me about yourself": (
                "I'm DatascienceAI, an AI assistant designed to help "
                "you learn, build and understand data science projects."
            ),

            "thanks": "You're welcome! 😊",
            "thank you": "You're welcome! Happy to help!",
            "great": "Glad you liked it! 😊",
            "awesome": "Awesome! Let's keep going. 🚀",
            "nice": "Great! What shall we do next?",

            "bye": "Goodbye! 👋 See you next time.",
            "goodbye": "Goodbye! Have a wonderful day!",
            "see you": "See you soon! 👋"
        }

    # ==================================
    # QUICK REPLY
    # ==================================

    def quick_reply(self, message):

        if not message:
            return None

        text = " ".join(message.strip().lower().split())
        text = text.rstrip("!.,? ")

        return self.quick_responses.get(text)

    # ==================================
    # INSTALLED MODELS
    # ==================================

    def get_installed_models(self, force_refresh=False):

        current_time = time.time()

        if (
            self.installed_cache
            and not force_refresh
            and current_time - self.cache_time < self.cache_duration
        ):
            return self.installed_cache.copy()

        try:

            response = self.client.get(
                f"{self.base_url}/api/tags"
            )

            response.raise_for_status()

            models = response.json().get("models", [])

            self.installed_cache = [
                model["name"] for model in models
            ]

            self.cache_time = current_time

            return self.installed_cache.copy()

        except httpx.HTTPError as error:

            raise RuntimeError(
                f"Unable to retrieve installed Ollama models: {error}"
            ) from error

    # ==================================
    # MODEL STATUS
    # ==================================

    def get_model_status(self):

        installed = self.get_installed_models()

        model_roles = {}

        for role, model in self.models.items():

            model_roles[role] = {
                "model": model,
                "installed": model in installed
            }

        return {
            "ollama_connected": True,
            "total_installed": len(installed),
            "installed_models": installed,
            "model_roles": model_roles
        }

    # ==================================
    # SELECT MODEL
    # ==================================

    def select_model(self, task="general", installed=None):

        if installed is None:
            installed = self.get_installed_models()

        candidates = self.preferences.get(
            task,
            self.preferences["general"]
        )

        for model in candidates:

            if model in installed:
                return model

        if installed:
            return installed[0]

        raise RuntimeError(
            "No Ollama models installed."
        )

    # ==================================
    # MODEL WARM-UP
    # ==================================

    def warm_up(self, model=None):

        try:

            installed = self.get_installed_models()

            selected_model = model or self.select_model(
                "general",
                installed
            )

            print(
                f"Warming up Ollama model: {selected_model}"
            )

            response = self.client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": selected_model,
                    "prompt": "Hello",
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {
                        "num_predict": 1
                    }
                }
            )

            response.raise_for_status()

            print(
                f"Ollama model ready: {selected_model}"
            )

        except Exception as error:

            print(
                f"Ollama warm-up failed: {error}"
            )

    def start_warm_up(self, model=None):

        thread = threading.Thread(
            target=self.warm_up,
            args=(model,),
            daemon=True
        )

        thread.start()

    # ==================================
    # TASK TOKEN LIMITS
    # ==================================

    def get_token_limit(self, task):

        token_limits = {
            "general": 256,
            "fast": 128,
            "explanation": 384,
            "reasoning": 512,
            "planning": 384,
            "coding": 768,
            "debugging": 512
        }

        return token_limits.get(task, 256)

    # ==================================
    # CHAT - NORMAL RESPONSE
    # ==================================

    def chat(
        self,
        message,
        task="general",
        model=None,
        system_prompt=None
    ):

        if not message or not message.strip():
            raise ValueError("Message cannot be empty.")

        message = message.strip()
        start_time = time.perf_counter()

        quick_response = self.quick_reply(message)

        if quick_response:

            return {
                "status": "success",
                "model": "fast-response",
                "task": "fast",
                "response": quick_response,
                "response_time": round(
                    time.perf_counter() - start_time, 4
                ),
                "performance": {
                    "load_duration": 0,
                    "prompt_tokens": 0,
                    "generated_tokens": 0,
                    "generation_time": 0,
                    "tokens_per_second": 0
                }
            }

        installed = self.get_installed_models()

        selected_model = model or self.select_model(
            task,
            installed
        )

        if selected_model not in installed:
            raise ValueError(
                f"Model not installed: {selected_model}. "
                f"Available models: {installed}"
            )

        default_prompt = (
            "You are DatascienceAI, a helpful AI assistant. "
            "Respond naturally and directly. "
            "Keep simple conversations short. "
            "For technical questions, provide accurate explanations "
            "with practical examples. "
            "Never invent dataset statistics or model metrics."
        )

        payload = {
            "model": selected_model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt or default_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.2,
                "num_predict": self.get_token_limit(task),
                "num_ctx": 4096
            }
        }

        try:

            response = self.client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )

            response.raise_for_status()

            result = response.json()

            content = (
                result.get("message", {})
                .get("content", "")
                .strip()
            )

            if not content:
                raise RuntimeError(
                    f"Model {selected_model} returned an empty response."
                )

            performance = {
                "load_duration": round(
                    result.get("load_duration", 0) / 1e9, 2
                ),
                "prompt_tokens": result.get(
                    "prompt_eval_count", 0
                ),
                "generated_tokens": result.get(
                    "eval_count", 0
                ),
                "generation_time": round(
                    result.get("eval_duration", 0) / 1e9, 2
                )
            }

            generation_time = performance["generation_time"]

            performance["tokens_per_second"] = round(
                performance["generated_tokens"] / generation_time,
                2
            ) if generation_time > 0 else 0

            return {
                "status": "success",
                "model": selected_model,
                "task": task,
                "response": content,
                "response_time": round(
                    time.perf_counter() - start_time, 2
                ),
                "performance": performance
            }

        except httpx.TimeoutException as error:

            raise RuntimeError(
                "Ollama request timed out. "
                "Try a shorter prompt or check system resources."
            ) from error

        except httpx.ConnectError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Check whether Ollama is running."
            ) from error

        except httpx.HTTPStatusError as error:

            raise RuntimeError(
                f"Ollama API error: {error.response.status_code}"
            ) from error

    # ==================================
    # CHAT - REAL-TIME STREAMING
    # ==================================

    def stream_chat(
        self,
        message,
        task="general",
        model=None,
        system_prompt=None
    ):

        if not message or not message.strip():
            raise ValueError("Message cannot be empty.")

        message = message.strip()

        quick_response = self.quick_reply(message)

        if quick_response:
            yield quick_response
            return

        installed = self.get_installed_models()

        selected_model = model or self.select_model(
            task,
            installed
        )

        if selected_model not in installed:
            raise RuntimeError(
                f"Model not installed: {selected_model}. "
                f"Available models: {installed}"
            )

        default_prompt = (
            "You are DatascienceAI, a helpful AI assistant. "
            "Respond naturally and directly. "
            "Keep simple conversations short. "
            "For technical questions, provide accurate explanations "
            "with practical examples. "
            "Never invent dataset statistics or model metrics."
        )

        payload = {
            "model": selected_model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt or default_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.2,
                "num_predict": self.get_token_limit(task),
                "num_ctx": 4096
            }
        }

        try:

            with self.client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():

                    if not line:
                        continue

                    data = json.loads(line)

                    if data.get("error"):
                        raise RuntimeError(data["error"])

                    content = (
                        data.get("message", {})
                        .get("content", "")
                    )

                    if content:
                        yield content

                    if data.get("done", False):
                        break

        except httpx.TimeoutException as error:

            raise RuntimeError(
                "Ollama streaming request timed out."
            ) from error

        except httpx.ConnectError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Check whether Ollama is running."
            ) from error

        except httpx.HTTPStatusError as error:

            raise RuntimeError(
                f"Ollama API error: {error.response.status_code}"
            ) from error

        except Exception as error:

            raise RuntimeError(
                f"Streaming generation failed: {error}"
            ) from error

    # ==================================
    # STREAMING WITH PERFORMANCE METRICS
    # ==================================

    def stream_chat_with_metadata(
        self,
        message,
        task="general",
        model=None,
        system_prompt=None
    ):

        if not message or not message.strip():
            raise ValueError("Message cannot be empty.")

        message = message.strip()
        start_time = time.perf_counter()

        # ----------------------------------
        # QUICK RESPONSE
        # ----------------------------------

        quick_response = self.quick_reply(message)

        if quick_response:

            yield {
                "type": "token",
                "content": quick_response
            }

            yield {
                "type": "metadata",
                "model": "fast-response",
                "task": "fast",
                "response_time": round(
                    time.perf_counter() - start_time, 4
                ),
                "performance": {
                    "prompt_tokens": 0,
                    "generated_tokens": 0,
                    "generation_time": 0,
                    "tokens_per_second": 0,
                    "load_duration": 0
                }
            }

            return

        # ----------------------------------
        # SELECT MODEL
        # ----------------------------------

        installed = self.get_installed_models()

        selected_model = model or self.select_model(
            task,
            installed
        )

        if selected_model not in installed:
            raise RuntimeError(
                f"Model not installed: {selected_model}. "
                f"Available models: {installed}"
            )

        default_prompt = (
            "You are DatascienceAI, a helpful AI assistant. "
            "Respond naturally and directly. "
            "Keep simple conversations short. "
            "For technical questions, provide accurate explanations "
            "with practical examples. "
            "Never invent dataset statistics or model metrics."
        )

        payload = {
            "model": selected_model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt or default_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.2,
                "num_predict": self.get_token_limit(task),
                "num_ctx": 4096
            }
        }

        # ----------------------------------
        # PERFORMANCE VARIABLES
        # ----------------------------------

        prompt_tokens = 0
        generated_tokens = 0
        generation_time = 0
        load_duration = 0
        completed = False

        try:

            with self.client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():

                    if not line:
                        continue

                    data = json.loads(line)

                    if data.get("error"):
                        raise RuntimeError(data["error"])

                    content = (
                        data.get("message", {})
                        .get("content", "")
                    )

                    if content:
                        yield {
                            "type": "token",
                            "content": content
                        }

                    if data.get("done", False):

                        completed = True

                        prompt_tokens = data.get(
                            "prompt_eval_count", 0
                        ) or 0

                        generated_tokens = data.get(
                            "eval_count", 0
                        ) or 0

                        generation_time = (
                            data.get("eval_duration", 0) or 0
                        ) / 1_000_000_000

                        load_duration = (
                            data.get("load_duration", 0) or 0
                        ) / 1_000_000_000

                        break

            if not completed:
                raise RuntimeError(
                    "Ollama stream ended before completion."
                )

            response_time = (
                time.perf_counter() - start_time
            )

            tokens_per_second = (
                generated_tokens / generation_time
                if generation_time > 0 else 0
            )

            yield {
                "type": "metadata",
                "model": selected_model,
                "task": task,
                "response_time": round(response_time, 3),
                "performance": {
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "generation_time": round(
                        generation_time, 4
                    ),
                    "tokens_per_second": round(
                        tokens_per_second, 2
                    ),
                    "load_duration": round(
                        load_duration, 4
                    )
                }
            }

        except httpx.TimeoutException as error:

            raise RuntimeError(
                "Ollama streaming request timed out."
            ) from error

        except httpx.ConnectError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Check whether Ollama is running."
            ) from error

        except httpx.HTTPStatusError as error:

            raise RuntimeError(
                f"Ollama API error: {error.response.status_code}"
            ) from error

        except Exception as error:

            raise RuntimeError(
                f"Streaming generation failed: {error}"
            ) from error

    # ==================================
    # CLOSE CONNECTION
    # ==================================

    def close(self):

        self.client.close()


# ==================================
# GLOBAL INSTANCE
# ==================================

llm_manager = LLMManager()