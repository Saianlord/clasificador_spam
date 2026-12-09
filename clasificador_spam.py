import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, precision_recall_fscore_support,
)


def configurar_estilo():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]


def aplicar_estilo_barras(figura, eje, titulo, etiqueta_y):
    figura.patch.set_facecolor("white")
    eje.set_facecolor("white")
    eje.spines["top"].set_visible(False)
    eje.spines["right"].set_visible(False)
    eje.spines["left"].set_visible(False)
    eje.spines["bottom"].set_color((0.82, 0.85, 0.88))
    eje.yaxis.grid(True, color=(0.91, 0.93, 0.95), linewidth=0.8)
    eje.set_axisbelow(True)
    eje.tick_params(axis="both", length=0, labelsize=11, colors=(0.2, 0.23, 0.28))
    eje.set_title(titulo, fontsize=14, fontweight="bold", pad=18, color=(0.12, 0.15, 0.2))
    eje.set_ylabel(etiqueta_y, fontsize=11, color=(0.25, 0.29, 0.35))


def graficar_distribucion(datos, carpeta):
    conteo = datos["etiqueta"].value_counts()
    categorias = ["No spam", "Spam"]
    valores = [int(conteo.get("no_spam", 0)), int(conteo.get("spam", 0))]
    colores = [(0.18, 0.44, 0.78), (0.85, 0.33, 0.31)]

    figura, eje = plt.subplots(figsize=(7, 4.6), dpi=200)
    barras = eje.bar(categorias, valores, color=colores, width=0.48)
    aplicar_estilo_barras(figura, eje, "Distribución de correos por clase", "Cantidad de correos")
    eje.set_ylim(0, max(valores) * 1.18)

    for barra, valor in zip(barras, valores):
        porcentaje = (valor / sum(valores)) * 100
        x = barra.get_x() + barra.get_width() / 2
        eje.text(x, valor + max(valores) * 0.03, f"{valor} ({porcentaje:.1f}%)",
                 ha="center", va="bottom", fontsize=11, fontweight="bold", color=(0.15, 0.18, 0.22))

    plt.tight_layout()
    figura.savefig(os.path.join(carpeta, "distribucion_clases.png"), facecolor="white")
    plt.close(figura)


def graficar_matriz(matriz, carpeta):
    etiquetas = ["No spam", "Spam"]
    figura, eje = plt.subplots(figsize=(6.2, 5.2), dpi=200)
    figura.patch.set_facecolor("white")
    eje.set_facecolor("white")
    eje.imshow(matriz, cmap="Blues", vmin=0, vmax=max(int(matriz.max()), 1) * 1.15)

    for fila in range(2):
        for columna in range(2):
            valor = int(matriz[fila, columna])
            color = "white" if valor > matriz.max() * 0.55 else (0.12, 0.16, 0.22)
            eje.text(columna, fila, str(valor), ha="center", va="center",
                     fontsize=18, fontweight="bold", color=color)

    eje.set_xticks([0, 1], etiquetas, fontsize=11, color=(0.2, 0.23, 0.28))
    eje.set_yticks([0, 1], etiquetas, fontsize=11, color=(0.2, 0.23, 0.28))
    eje.tick_params(axis="both", length=0)
    for borde in eje.spines.values():
        borde.set_visible(False)

    eje.set_title("Matriz de confusión", fontsize=14, fontweight="bold", pad=18, color=(0.12, 0.15, 0.2))
    eje.set_xlabel("Clase predicha", fontsize=11, labelpad=10, color=(0.25, 0.29, 0.35))
    eje.set_ylabel("Clase real", fontsize=11, labelpad=10, color=(0.25, 0.29, 0.35))

    plt.tight_layout()
    figura.savefig(os.path.join(carpeta, "matriz_confusion.png"), facecolor="white")
    plt.close(figura)


def graficar_metricas(metricas, carpeta):
    nombres = list(metricas.keys())
    valores = [metricas[nombre] * 100 for nombre in nombres]
    colores = [(0.18, 0.44, 0.78), (0.16, 0.58, 0.56), (0.27, 0.52, 0.71), (0.22, 0.36, 0.64)]

    figura, eje = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    barras = eje.bar(nombres, valores, color=colores, width=0.5)
    aplicar_estilo_barras(figura, eje, "Desempeño del modelo Naive Bayes", "Porcentaje (%)")
    eje.set_ylim(0, 114)

    for barra, valor in zip(barras, valores):
        x = barra.get_x() + barra.get_width() / 2
        eje.text(x, valor + 2.2, f"{valor:.2f}%", ha="center", va="bottom",
                 fontsize=10.5, fontweight="bold", color=(0.15, 0.18, 0.22))

    plt.tight_layout()
    figura.savefig(os.path.join(carpeta, "metricas_modelo.png"), facecolor="white")
    plt.close(figura)


def ejecutar():
    base = os.path.dirname(os.path.abspath(__file__))
    carpeta_evidencias = os.path.join(base, "evidencias")
    os.makedirs(carpeta_evidencias, exist_ok=True)
    configurar_estilo()

    datos = pd.read_csv(os.path.join(base, "correos.csv"))
    texto = datos["texto"]
    etiqueta = datos["etiqueta"]

    x_train, x_test, y_train, y_test = train_test_split(
        texto, etiqueta, test_size=0.20, random_state=42, stratify=etiqueta
    )

    vectorizador = TfidfVectorizer()
    x_train_tfidf = vectorizador.fit_transform(x_train)
    x_test_tfidf = vectorizador.transform(x_test)

    modelo = MultinomialNB()
    modelo.fit(x_train_tfidf, y_train)
    predicciones = modelo.predict(x_test_tfidf)

    exactitud = accuracy_score(y_test, predicciones)
    precision = precision_score(y_test, predicciones, pos_label="spam")
    recall = recall_score(y_test, predicciones, pos_label="spam")
    f1 = f1_score(y_test, predicciones, pos_label="spam")

    clases = ["no_spam", "spam"]
    matriz = confusion_matrix(y_test, predicciones, labels=clases)
    prec_c, rec_c, f1_c, sop_c = precision_recall_fscore_support(y_test, predicciones, labels=clases)

    metricas = {"Exactitud": exactitud, "Precisión": precision, "Recall": recall, "F1-Score": f1}
    graficar_distribucion(datos, carpeta_evidencias)
    graficar_matriz(matriz, carpeta_evidencias)
    graficar_metricas(metricas, carpeta_evidencias)

    correos_nuevos = [
        "URGENTE: Tu cuenta bancaria será suspendida hoy, ingresa tu clave y código de seguridad en este enlace para desbloquearla.",
        "Hola Laura, te comparto la minuta de la reunión de presupuesto trimestral para revisarla mañana a las 10:30 en la oficina.",
        "Felicidades, ganaste un bono exclusivo de 50,000 pesos sin sorteo; reclama tu premio hoy mismo haciendo clic aquí.",
        "Buen día equipo, les recuerdo que los recibos de nómina de noviembre ya están disponibles en el portal interno.",
    ]
    vectores_nuevos = vectorizador.transform(correos_nuevos)
    predicciones_nuevas = modelo.predict(vectores_nuevos)
    probabilidades_nuevas = modelo.predict_proba(vectores_nuevos)

    lineas = [
        "============================================================",
        "   CLASIFICADOR DE CORREOS SPAM CON NAIVE BAYES (TF-IDF)",
        "============================================================",
        f"Total de correos analizados : {len(datos)}",
        f"Conjunto de entrenamiento   : {len(x_train)} correos (80%)",
        f"Conjunto de prueba          : {len(x_test)} correos (20%)",
        f"Vocabulario TF-IDF          : {len(vectorizador.vocabulary_)} términos",
        "",
        "MÉTRICAS GENERALES DEL MODELO",
        "------------------------------------------------------------",
        f"Exactitud : {exactitud * 100:6.2f}% ({exactitud:.4f})",
        f"Precisión : {precision * 100:6.2f}% ({precision:.4f})",
        f"Recall    : {recall * 100:6.2f}% ({recall:.4f})",
        f"F1-Score  : {f1 * 100:6.2f}% ({f1:.4f})",
        "",
        "DESGLOSE POR CLASE",
        "------------------------------------------------------------",
        f"{'Clase':<12} {'Precisión':>10} {'Recall':>10} {'F1-Score':>10} {'Correos':>10}",
        f"{'No spam':<12} {prec_c[0]:>10.4f} {rec_c[0]:>10.4f} {f1_c[0]:>10.4f} {int(sop_c[0]):>10}",
        f"{'Spam':<12} {prec_c[1]:>10.4f} {rec_c[1]:>10.4f} {f1_c[1]:>10.4f} {int(sop_c[1]):>10}",
        "",
        "MATRIZ DE CONFUSIÓN (Real vs. Predicho)",
        "------------------------------------------------------------",
        f"Verdaderos No spam : {int(matriz[0, 0]):<4} | Falsos Spam    : {int(matriz[0, 1])}",
        f"Falsos No spam     : {int(matriz[1, 0]):<4} | Verdaderos Spam: {int(matriz[1, 1])}",
        "",
        "PRUEBAS DE PREDICCIÓN CON CORREOS NUEVOS",
        "------------------------------------------------------------",
    ]

    clases_modelo = list(modelo.classes_)
    for numero, (correo, resultado, prob) in enumerate(
        zip(correos_nuevos, predicciones_nuevas, probabilidades_nuevas), start=1
    ):
        etiqueta_texto = "SPAM" if resultado == "spam" else "NO SPAM"
        confianza = prob[clases_modelo.index(resultado)] * 100
        lineas.append(f"Prueba {numero}: [{etiqueta_texto} - Confianza: {confianza:.2f}%]")
        lineas.append(f"  Correo: {correo}")

    lineas.extend(["", "Gráficas y reporte guardados correctamente en evidencias/ y resultados.txt."])
    reporte = "\n".join(lineas)

    with open(os.path.join(base, "resultados.txt"), "w", encoding="utf-8") as archivo:
        archivo.write(reporte + "\n")
    print(reporte)


if __name__ == "__main__":
    ejecutar()
