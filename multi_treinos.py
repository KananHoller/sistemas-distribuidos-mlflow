import os
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# === CREDENCIAIS DO MINIO ===
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "minio_admin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minio_password"
# ============================

# Conectar ao servidor MLflow
mlflow.set_tracking_uri("http://localhost:5001")

# Criar uma "Pasta" (Experimento) separada no MLflow para ficar organizado
mlflow.set_experiment("Comparacao_de_Modelos_Iris")

if __name__ == "__main__":
    # 1. Carregar os dados e dividir em Treino e Teste
    data = load_iris()
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Definir 3 configurações de modelos diferentes para o "Workflow"
    modelos = {
        "Random_Forest_Basico": RandomForestClassifier(n_estimators=50, max_depth=2, random_state=42),
        "Decision_Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random_Forest_Avancado": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    }

    # 3. Executar um pipeline para cada modelo
    for nome_modelo, modelo in modelos.items():
        with mlflow.start_run(run_name=nome_modelo):
            
            # Treinar o modelo
            modelo.fit(X_train, y_train)
            previsoes = modelo.predict(X_test)

            # Calcular 4 métricas diferentes
            acuracia = accuracy_score(y_test, previsoes)
            precisao = precision_score(y_test, previsoes, average='macro')
            recall = recall_score(y_test, previsoes, average='macro')
            f1 = f1_score(y_test, previsoes, average='macro')

            print(f"--- Treinando: {nome_modelo} ---")
            print(f"Acurácia: {acuracia:.4f} | Precisão: {precisao:.4f}")

            # Logar os Parâmetros (Configurações da máquina)
            if hasattr(modelo, 'max_depth'):
                mlflow.log_param("max_depth", modelo.max_depth)
            if hasattr(modelo, 'n_estimators'):
                mlflow.log_param("n_estimators", modelo.n_estimators)

            # Logar todas as Métricas de uma vez
            mlflow.log_metrics({
                "acuracia": acuracia,
                "precisao": precisao,
                "recall": recall,
                "f1_score": f1
            })

            # Salvar o modelo e inferir a assinatura (formato de entrada/saída)
            assinatura = infer_signature(X_train, previsoes)
            mlflow.sklearn.log_model(modelo, "model", signature=assinatura)

    print("\n✅ Todos os 3 modelos foram treinados e enviados para o MinIO!")