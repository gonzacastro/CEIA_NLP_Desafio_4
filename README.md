# Desafío 4 - Procesamiento de Lenguaje Natural I (CEIA - FIUBA)

Traductor inglés-español con un modelo seq2seq (encoder-decoder con LSTM), partiendo del traductor visto en clase y entrenado con 50 mil pares del dataset `spa-eng` de Tatoeba.

El trabajo está en [Desafio_4.ipynb](Desafio_4.ipynb). Comparamos modelos de 128, 256 y 512 unidades: el mejor fue el de 256 (51% de accuracy en validación y BLEU 16 con beam search), y el de 512 sobreajusta. Traducimos con greedy y beam search, medimos BLEU y vemos cómo empeora la traducción con el largo de la oración.

Los pesos de los tres modelos y la historia del entrenamiento están en `modelos/`, así que el notebook corre sin volver a entrenar. Para entrenar de cero hay que poner `ENTRENAR = True` (tarda unas 4 horas sin GPU).

Para correrlo hace falta `tensorflow`, `numpy`, `matplotlib`, `nltk` y `gdown` (con uv alcanza con `uv sync`). El dataset y los embeddings de GloVe se bajan solos la primera vez a la carpeta `datos/`.
