def _call_llm(self, prompt: str, system_prompt: str = None,
              response_format: str = "json", stage: str = "unspecified") -> str:
    """\n        Call LLM API with retry mechanism, timeout, and cost tracking\n        \n        Args:\n            prompt: User prompt\n            system_prompt: System prompt (optional)\n            response_format: Expected response format ('json' or 'text')\n            \n        Returns:\n            LLM response string\n        """
    if not self.use_api:
        return ""

    # Enforce the hard request budget before the retry loop. Failed
    # requests also consume a provider-side attempt.
    if self.request_attempts >= self.max_api_calls:
        warnings.warn(
            f"API request budget exceeded ({self.request_attempts}/{self.max_api_calls}). "
            f"Falling back to rule-based strategy.",
            UserWarning
        )
        self.fallback_response_count += 1
        self.call_log.append({
            'stage': stage,
            'status': 'budget_exhausted',
            'attempts': 0,
            'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        })
        return ""

    # Retry loop
    last_error = None
    for attempt in range(self.max_retries):
        if self.request_attempts >= self.max_api_calls:
            warnings.warn(
                f"API request budget exhausted during retry "
                f"({self.request_attempts}/{self.max_api_calls}). "
                f"Falling back to rule-based strategy.",
                UserWarning
            )
            self.fallback_response_count += 1
            self.call_log.append({
                'stage': stage,
                'status': 'budget_exhausted',
                'attempts': attempt,
                'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            })
            return ""

        self.request_attempts += 1
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # Build API call arguments
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "timeout": self.timeout
            }

            # Add OpenRouter extra headers if using custom base_url
            if self.base_url:
                kwargs["extra_headers"] = {
                    "HTTP-Referer": self.site_url,
                    "X-Title": self.site_name
                }

            # Use JSON mode for compatible models (OpenAI direct only)
            if response_format == "json" and "gpt-4" in self.model.lower() and not self.base_url:
                kwargs["response_format"] = {"type": "json_object"}

            # Make API call with timeout
            start_time = time.time()
            response = self.client.chat.completions.create(**kwargs)
            elapsed_time = time.time() - start_time

            # Update cost tracking
            self.api_call_count += 1
            usage = getattr(response, 'usage', None)
            input_tokens = int(getattr(usage, 'prompt_tokens', 0) or 0)
            output_tokens = int(getattr(usage, 'completion_tokens', 0) or 0)
            total_tokens = int(
                getattr(usage, 'total_tokens', input_tokens + output_tokens)
                or (input_tokens + output_tokens)
            )
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_tokens_used += total_tokens
            self.call_log.append({
                'stage': stage,
                'status': 'success',
                'attempt': attempt + 1,
                'elapsed_seconds': round(elapsed_time, 6),
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': total_tokens,
                'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            })

            # Log success
            if attempt > 0:
                print(f"  [OK] LLM API call succeeded on attempt {attempt + 1}")

            return response.choices[0].message.content

        except Exception as e:
            last_error = e
            self.failed_attempts += 1
            error_msg = str(e)

            # Check for specific error types
            if "timeout" in error_msg.lower():
                warnings.warn(
                    f"LLM API timeout (attempt {attempt + 1}/{self.max_retries}): {error_msg}",
                    UserWarning
                )
            elif "rate_limit" in error_msg.lower() or "429" in error_msg:
                warnings.warn(
                    f"LLM API rate limit (attempt {attempt + 1}/{self.max_retries}), "
                    f"waiting {2 ** attempt}s...",
                    UserWarning
                )
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                warnings.warn(
                    f"LLM API call failed (attempt {attempt + 1}/{self.max_retries}): {error_msg}",
                    UserWarning
                )

            # Wait before retry (except on last attempt)
            if attempt < self.max_retries - 1:
                time.sleep(1)

    # All retries failed
    warnings.warn(
        f"LLM API call failed after {self.max_retries} attempts. "
        f"Last error: {last_error}. "
        f"Falling back to rule-based strategy.",
        UserWarning
    )
    self.call_log.append({
        'stage': stage,
        'status': 'failed',
        'attempts': self.max_retries,
        'error_type': type(last_error).__name__ if last_error else 'UnknownError',
        'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
    })
    self.fallback_response_count += 1
    return ""
