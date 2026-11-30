"""Modelo de referencia preentrenado (XLM-RoBERTa) usado como techo de comparación.

Es el único paquete autorizado a importar `transformers` o a llamar `from_pretrained`. Las
ramas A y B, el Gatekeeper y la línea base TF-IDF se entrenan desde cero y no pueden depender de
este paquete; solo los puntos de entrada lo cargan, para comparar sus predicciones con las
demás ramas. La prueba `test_reglas_dependencias.py` hace cumplir esta separación.
"""
