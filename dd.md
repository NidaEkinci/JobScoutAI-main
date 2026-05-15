IndexError: index 2683113242624 is out of bounds for dimension 0 with size 507
Traceback:
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\streamlit\runtime\scriptrunner\exec_code.py", line 129, in exec_func_with_error_handling
    result = func()
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\streamlit\runtime\scriptrunner\script_runner.py", line 689, in code_to_exec
    exec(code, module.__dict__)  # noqa: S102
    ~~~~^^^^^^^^^^^^^^^^^^^^^^^
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\app_gte.py", line 123, in <module>
    jobs     = api_ara(temiz_cv, semantic_pool)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\app_gte.py", line 53, in api_ara
    vektor = model.encode(cv_metni, normalize_embeddings=True).tolist()
             ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\torch\utils\_contextlib.py", line 124, in decorate_context
    return func(*args, **kwargs)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\sentence_transformers\util\decorators.py", line 41, in wrapper
    return func(*args, **kwargs)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\sentence_transformers\sentence_transformer\model.py", line 657, in encode
    out_features = self.forward(features, **kwargs)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\sentence_transformers\base\model.py", line 492, in forward
    input = module(input, **module_kwargs)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\torch\nn\modules\module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\torch\nn\modules\module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\sentence_transformers\base\modules\transformer.py", line 1090, in forward
    model_output = model_method(**filtered_kwargs)
File "C:\Users\zgren\.cache\huggingface\modules\transformers_modules\Alibaba_hyphen_NLP\new_hyphen_impl\40ced75c3017eb27626c9d4ea981bde21a2662f4\modeling.py", line 901, in forward
    (embedding_output, attention_mask, rope_embeds, length) = self.embeddings(
                                                              ~~~~~~~~~~~~~~~^
        unpad_inputs,
        ^^^^^^^^^^^^^
    ...<5 lines>...
        inputs_embeds=inputs_embeds
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\torch\nn\modules\module.py", line 1778, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
File "C:\Users\zgren\Desktop\nidanida\JobScoutAI-main\JobScoutAI-main\venv\Lib\site-packages\torch\nn\modules\module.py", line 1789, in _call_impl
    return forward_call(*args, **kwargs)
File "C:\Users\zgren\.cache\huggingface\modules\transformers_modules\Alibaba_hyphen_NLP\new_hyphen_impl\40ced75c3017eb27626c9d4ea981bde21a2662f4\modeling.py", line 392, in forward
    rope_cos = rope_cos[position_ids].unsqueeze(2)  # [bs, seq_len, 1, dim]
               ~~~~~~~~^^^^^^^^^^^^^^


cv yüklediğimde ekranda bu yazıyor ayrıca terminalde de farklı bir hata var 