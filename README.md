# App: Regresión lineal (Finanzas personales) — Descenso por gradiente

## Qué hace
Entrena un modelo de **regresión lineal** con **descenso por gradiente** para predecir:
- x: ingreso mensual (miles de pesos)
- y: gasto mensual en tarjeta (miles de pesos)

Modelo:  y_hat = w*x + b  
Objetivo: minimizar MSE.

## Controles
- w inicial, b inicial
- α (learning rate)
- iteraciones (hasta 100,000)
- n (entre 1,000 y 30,000)
- seed (opcional)

## Ejecutar local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar sin login (Streamlit Community Cloud)
1) Sube `app.py` y `requirements.txt` a un repo público en GitHub.
2) En Streamlit Community Cloud crea una app apuntando a `app.py`.

> Tip: si salen NaN/inf, reduce α.
