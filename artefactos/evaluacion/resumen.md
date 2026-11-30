# Comparación de modelos

## Prueba interna (corpus 2018)

| modelo | f1_macro | f1_macro_ic95_inferior | f1_macro_ic95_superior | f1_falsa | f1_veridica | roc_auc | ece | latencia_p50_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linea_base_tfidf | 0.878 | 0.825 | 0.928 | 0.881 | 0.874 | 0.923 | 0.136 | 6.237 |
| rama_a_bigru | 0.777 | 0.705 | 0.842 | 0.783 | 0.770 | 0.810 | 0.096 | 79.691 |
| control_estilometria | 0.724 | 0.647 | 0.792 | 0.673 | 0.776 | 0.835 | 0.082 | 9.562 |
| rama_b_espanol | 0.659 | 0.575 | 0.734 | 0.689 | 0.630 | 0.684 | 0.106 | 14.037 |
| control_longitud | 0.589 | 0.509 | 0.669 | 0.565 | 0.612 | 0.636 | 0.109 | 2.894 |
| rama_b_cero_disparo | 0.468 | 0.384 | 0.551 | 0.663 | 0.273 | 0.579 | 0.137 | 14.914 |
| rama_b_cero_disparo_solo_titular | 0.380 | 0.318 | 0.451 | 0.657 | 0.104 | 0.578 | 0.177 | 7.903 |

## FakeDeS 2021 (fuera de dominio)

| modelo | f1_macro | f1_macro_ic95_inferior | f1_macro_ic95_superior | f1_falsa | f1_veridica | roc_auc | ece | latencia_p50_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linea_base_tfidf | 0.704 | 0.664 | 0.739 | 0.665 | 0.743 | 0.783 | 0.074 | 6.237 |
| control_longitud | 0.645 | 0.605 | 0.683 | 0.586 | 0.704 | 0.727 | 0.065 | 2.894 |
| rama_a_bigru | 0.629 | 0.588 | 0.669 | 0.558 | 0.700 | 0.684 | 0.115 | 79.691 |
| control_estilometria | 0.612 | 0.568 | 0.653 | 0.496 | 0.727 | 0.737 | 0.133 | 9.562 |
| rama_b_espanol | 0.545 | 0.504 | 0.584 | 0.533 | 0.558 | 0.557 | 0.139 | 14.037 |
| rama_b_cero_disparo_solo_titular | 0.397 | 0.359 | 0.433 | 0.640 | 0.153 | 0.463 | 0.190 | 7.903 |
| rama_b_cero_disparo | 0.391 | 0.357 | 0.426 | 0.631 | 0.151 | 0.520 | 0.131 | 14.914 |

## Brecha de transferencia (adaptación en español − cero disparo)

| familia | conjunto | f1_adaptacion_espanol | f1_cero_disparo | brecha_transferencia |
| --- | --- | --- | --- | --- |
| rama_b | prueba_fakedes | 0.545 | 0.391 | 0.154 |
| rama_b | prueba_interna | 0.659 | 0.468 | 0.191 |
