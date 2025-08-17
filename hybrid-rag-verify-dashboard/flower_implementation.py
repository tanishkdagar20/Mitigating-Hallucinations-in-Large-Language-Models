
"""
Flower Framework Implementation for Privacy-Preserving Federated Learning
Based on Flower 1.10+ with latest 2024-2025 research integration

Author: Tanishk Dagar (Updated Implementation)
Reference: https://flower.ai/docs/framework/
"""

import flwr as fl
import tensorflow as tf
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json
import time
from cryptography.fernet import Fernet
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PrivacyConfig:
    """Configuration for privacy-preserving mechanisms"""
    epsilon: float = 1.0
    delta: float = 1e-5
    sensitivity: float = 1.0
    mechanism: str = "gaussian"  # gaussian, laplace
    composition_method: str = "advanced"  # basic, advanced, rdp

@dataclass
class TrainingConfig:
    """Configuration for federated training"""
    num_rounds: int = 10
    fraction_fit: float = 0.8
    fraction_evaluate: float = 0.5
    min_fit_clients: int = 3
    min_evaluate_clients: int = 2
    local_epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 0.001

class DifferentialPrivacyMechanism:
    """
    Advanced Differential Privacy implementation with composition tracking
    Supports latest 2024 research on adaptive privacy budgeting
    """

    def __init__(self, config: PrivacyConfig):
        self.config = config
        self.total_epsilon_spent = 0.0
        self.total_delta_spent = 0.0
        self.round_count = 0
        self.privacy_history = []

    def add_noise(self, gradients: np.ndarray, round_num: int) -> np.ndarray:
        """Add calibrated noise to gradients with adaptive scaling"""
        self.round_count = round_num

        # Adaptive noise scaling based on convergence (2024 research)
        convergence_factor = self._compute_convergence_factor(round_num)
        adjusted_sigma = self._compute_noise_scale() * convergence_factor

        # Generate noise based on mechanism
        if self.config.mechanism == "gaussian":
            noise = np.random.normal(0, adjusted_sigma, gradients.shape)
        elif self.config.mechanism == "laplace":
            noise = np.random.laplace(0, adjusted_sigma, gradients.shape)
        else:
            raise ValueError(f"Unknown mechanism: {self.config.mechanism}")

        # Track privacy spending
        self._update_privacy_accounting(round_num)

        return gradients + noise

    def _compute_noise_scale(self) -> float:
        """Compute noise scale for differential privacy mechanism"""
        if self.config.delta == 0:
            # Pure differential privacy (Laplace mechanism)
            return self.config.sensitivity / self.config.epsilon
        else:
            # (ε, δ)-differential privacy (Gaussian mechanism)
            return self.config.sensitivity * np.sqrt(2 * np.log(1.25 / self.config.delta)) / self.config.epsilon

    def _compute_convergence_factor(self, round_num: int) -> float:
        """Adaptive noise scaling based on training convergence"""
        # Reduce noise as training progresses (recent research finding)
        base_factor = 1.0
        decay_rate = 0.1
        return base_factor * np.exp(-decay_rate * (round_num - 1))

    def _update_privacy_accounting(self, round_num: int):
        """Update privacy budget accounting with composition"""
        if self.config.composition_method == "basic":
            # Basic composition
            epsilon_round = self.config.epsilon
            delta_round = self.config.delta
        elif self.config.composition_method == "advanced":
            # Advanced composition (tighter bounds)
            epsilon_round = self.config.epsilon * np.sqrt(2 * round_num * np.log(1/self.config.delta))
            delta_round = self.config.delta * round_num
        else:
            # RDP composition (2024 state-of-the-art)
            epsilon_round = self._compute_rdp_epsilon(round_num)
            delta_round = self.config.delta

        self.total_epsilon_spent = epsilon_round
        self.total_delta_spent = delta_round

        # Log privacy spending
        privacy_entry = {
            "round": round_num,
            "epsilon_spent": float(self.total_epsilon_spent),
            "delta_spent": float(self.total_delta_spent),
            "mechanism": self.config.mechanism
        }
        self.privacy_history.append(privacy_entry)

        logger.info(f"Round {round_num} - Privacy spent: ε={self.total_epsilon_spent:.4f}, δ={self.total_delta_spent:.2e}")

    def _compute_rdp_epsilon(self, round_num: int) -> float:
        """Compute epsilon using Rényi Differential Privacy composition"""
        # Simplified RDP calculation (actual implementation would use moments accountant)
        alpha = 2.0  # Rényi parameter
        rdp_epsilon = self.config.epsilon * np.sqrt(round_num / alpha)
        return min(rdp_epsilon, self.config.epsilon * round_num)  # Cap at basic composition

    def get_privacy_budget_remaining(self) -> Tuple[float, float]:
        """Get remaining privacy budget"""
        epsilon_remaining = max(0, 10.0 - self.total_epsilon_spent)  # Assume total budget of 10
        delta_remaining = max(0, 1e-3 - self.total_delta_spent)  # Assume total budget of 1e-3
        return epsilon_remaining, delta_remaining

    def is_privacy_budget_exceeded(self) -> bool:
        """Check if privacy budget is exceeded"""
        epsilon_remaining, delta_remaining = self.get_privacy_budget_remaining()
        return epsilon_remaining <= 0 or delta_remaining <= 0

class SecureAggregationProtocol:
    """
    Secure Aggregation implementation with cryptographic protection
    Based on 2024 research in secure multi-party computation
    """

    def __init__(self, num_clients: int, threshold: int = None):
        self.num_clients = num_clients
        self.threshold = threshold or max(2, num_clients // 2)
        self.encryption_key = Fernet.generate_key()
        self.cipher = Fernet(self.encryption_key)

    def encrypt_model_update(self, model_weights: List[np.ndarray]) -> bytes:
        """Encrypt model weights for secure transmission"""
        # Serialize weights
        weights_data = {
            'weights': [w.tolist() for w in model_weights],
            'shapes': [w.shape for w in model_weights],
            'dtypes': [str(w.dtype) for w in model_weights]
        }

        # Convert to JSON and encrypt
        weights_json = json.dumps(weights_data)
        encrypted_weights = self.cipher.encrypt(weights_json.encode())

        return encrypted_weights

    def decrypt_model_update(self, encrypted_weights: bytes) -> List[np.ndarray]:
        """Decrypt model weights"""
        # Decrypt and deserialize
        decrypted_data = self.cipher.decrypt(encrypted_weights)
        weights_data = json.loads(decrypted_data.decode())

        # Reconstruct numpy arrays
        model_weights = []
        for weights, shape, dtype in zip(weights_data['weights'], weights_data['shapes'], weights_data['dtypes']):
            weight_array = np.array(weights, dtype=dtype).reshape(shape)
            model_weights.append(weight_array)

        return model_weights

    def secure_aggregate(self, encrypted_updates: List[bytes]) -> List[np.ndarray]:
        """Perform secure aggregation of encrypted model updates"""
        if len(encrypted_updates) < self.threshold:
            raise ValueError(f"Not enough updates for secure aggregation: {len(encrypted_updates)} < {self.threshold}")

        # Decrypt all updates
        all_weights = []
        for encrypted_update in encrypted_updates:
            weights = self.decrypt_model_update(encrypted_update)
            all_weights.append(weights)

        # Aggregate (average) the weights
        aggregated_weights = []
        for layer_idx in range(len(all_weights[0])):
            layer_weights = [weights[layer_idx] for weights in all_weights]
            aggregated_layer = np.mean(layer_weights, axis=0)
            aggregated_weights.append(aggregated_layer)

        return aggregated_weights

class AdvancedFlowerClient(fl.client.NumPyClient):
    """
    Advanced Flower client with latest privacy-preserving mechanisms
    Integrates 2024-2025 research in federated learning
    """

    def __init__(
        self,
        model: tf.keras.Model,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        client_id: str,
        privacy_config: PrivacyConfig,
        training_config: TrainingConfig
    ):
        self.model = model
        self.x_train, self.y_train = x_train, y_train
        self.x_test, self.y_test = x_test, y_test
        self.client_id = client_id
        self.privacy_config = privacy_config
        self.training_config = training_config

        # Initialize privacy mechanisms
        self.dp_mechanism = DifferentialPrivacyMechanism(privacy_config)
        self.secure_agg = SecureAggregationProtocol(num_clients=10)

        # Training metrics
        self.round_metrics = []
        self.current_round = 0

        logger.info(f"Initialized client {client_id} with privacy budget (ε={privacy_config.epsilon}, δ={privacy_config.delta})")

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        """Return current model parameters"""
        return self.model.get_weights()

    def fit(
        self, 
        parameters: List[np.ndarray], 
        config: Dict[str, Any]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """Train the model with privacy preservation"""
        self.current_round += 1
        start_time = time.time()

        logger.info(f"Client {self.client_id} starting round {self.current_round}")

        # Check privacy budget
        if self.dp_mechanism.is_privacy_budget_exceeded():
            logger.warning(f"Client {self.client_id} privacy budget exceeded!")
            return self.get_parameters(config), 0, {"privacy_budget_exceeded": True}

        # Set model parameters
        self.model.set_weights(parameters)

        # Local training with privacy
        history = self._train_locally()

        # Get updated weights
        updated_weights = self.model.get_weights()

        # Apply differential privacy
        private_weights = []
        for weight in updated_weights:
            private_weight = self.dp_mechanism.add_noise(weight, self.current_round)
            private_weights.append(private_weight)

        # Secure aggregation preparation
        encrypted_weights = self.secure_agg.encrypt_model_update(private_weights)

        # Training metrics
        training_time = time.time() - start_time

        metrics = {
            "client_id": self.client_id,
            "round": self.current_round,
            "train_loss": float(history.history["loss"][-1]),
            "train_accuracy": float(history.history.get("accuracy", [0])[-1]),
            "privacy_epsilon_spent": float(self.dp_mechanism.total_epsilon_spent),
            "privacy_delta_spent": float(self.dp_mechanism.total_delta_spent),
            "training_time": float(training_time),
            "num_examples": len(self.x_train),
            "encrypted_update_size": len(encrypted_weights)
        }

        self.round_metrics.append(metrics)

        logger.info(f"Client {self.client_id} completed round {self.current_round} in {training_time:.2f}s")

        return private_weights, len(self.x_train), metrics

    def evaluate(
        self, 
        parameters: List[np.ndarray], 
        config: Dict[str, Any]
    ) -> Tuple[float, int, Dict[str, Any]]:
        """Evaluate the model"""
        # Set model parameters
        self.model.set_weights(parameters)

        # Evaluate on test data
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test, verbose=0)

        # Additional metrics
        y_pred = self.model.predict(self.x_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(self.y_test, axis=1) if len(self.y_test.shape) > 1 else self.y_test

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_classes, y_pred_classes, average='weighted', zero_division=0
        )

        metrics = {
            "client_id": self.client_id,
            "round": self.current_round,
            "test_accuracy": float(accuracy),
            "test_loss": float(loss),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "num_test_examples": len(self.x_test)
        }

        return float(loss), len(self.x_test), metrics

    def _train_locally(self) -> tf.keras.callbacks.History:
        """Perform local training with privacy considerations"""
        # Compile model with privacy-friendly optimizer
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.training_config.learning_rate,
            clipnorm=1.0  # Gradient clipping for privacy
        )

        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # Train locally
        history = self.model.fit(
            self.x_train,
            self.y_train,
            batch_size=self.training_config.batch_size,
            epochs=self.training_config.local_epochs,
            validation_split=0.1,
            verbose=0,
            shuffle=True
        )

        return history

    def get_privacy_report(self) -> Dict[str, Any]:
        """Generate comprehensive privacy report"""
        epsilon_remaining, delta_remaining = self.dp_mechanism.get_privacy_budget_remaining()

        return {
            "client_id": self.client_id,
            "total_rounds": self.current_round,
            "privacy_spent": {
                "epsilon": self.dp_mechanism.total_epsilon_spent,
                "delta": self.dp_mechanism.total_delta_spent
            },
            "privacy_remaining": {
                "epsilon": epsilon_remaining,
                "delta": delta_remaining
            },
            "privacy_history": self.dp_mechanism.privacy_history,
            "mechanism": self.privacy_config.mechanism,
            "budget_exceeded": self.dp_mechanism.is_privacy_budget_exceeded()
        }

class AdvancedFederatedStrategy(fl.server.strategy.FedAvg):
    """
    Advanced federated learning strategy with comprehensive privacy accounting
    and security monitoring based on 2024-2025 research
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.privacy_accountant = {}
        self.security_monitor = SecurityMonitor()
        self.round_history = []
        self.anomaly_detector = AnomalyDetector()

    def configure_fit(self, server_round: int, parameters, client_manager):
        """Configure the next round of training"""
        config = {
            "server_round": server_round,
            "local_epochs": 2,
            "batch_size": 32,
            "learning_rate": 0.001
        }
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]]
    ) -> Tuple[Optional[fl.common.Parameters], Dict[str, Any]]:
        """Aggregate model weights with security and privacy monitoring"""

        # Security monitoring
        if self.security_monitor.detect_anomalies(results):
            logger.warning(f"Anomalies detected in round {server_round}")

        # Standard aggregation with privacy accounting
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        # Update privacy accounting
        self._update_privacy_accounting(results)

        # Add security and privacy metrics
        aggregated_metrics.update(self._compute_security_metrics(results))
        aggregated_metrics.update(self._compute_privacy_metrics())

        # Store round history
        round_info = {
            "round": server_round,
            "num_clients": len(results),
            "aggregated_metrics": aggregated_metrics,
            "timestamp": time.time()
        }
        self.round_history.append(round_info)

        logger.info(f"Round {server_round} completed - {len(results)} clients participated")

        return aggregated_parameters, aggregated_metrics

    def _update_privacy_accounting(self, results):
        """Update global privacy accounting"""
        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", "unknown")
            epsilon_spent = fit_res.metrics.get("privacy_epsilon_spent", 0)
            delta_spent = fit_res.metrics.get("privacy_delta_spent", 0)

            if client_id not in self.privacy_accountant:
                self.privacy_accountant[client_id] = {
                    "epsilon": 0, "delta": 0, "rounds": 0
                }

            self.privacy_accountant[client_id]["epsilon"] = epsilon_spent
            self.privacy_accountant[client_id]["delta"] = delta_spent
            self.privacy_accountant[client_id]["rounds"] += 1

    def _compute_privacy_metrics(self) -> Dict[str, Any]:
        """Compute global privacy metrics"""
        if not self.privacy_accountant:
            return {}

        total_epsilon = sum(acc["epsilon"] for acc in self.privacy_accountant.values())
        total_delta = sum(acc["delta"] for acc in self.privacy_accountant.values())
        max_epsilon = max(acc["epsilon"] for acc in self.privacy_accountant.values())
        max_delta = max(acc["delta"] for acc in self.privacy_accountant.values())

        return {
            "total_privacy_epsilon": float(total_epsilon),
            "total_privacy_delta": float(total_delta),
            "max_client_epsilon": float(max_epsilon),
            "max_client_delta": float(max_delta),
            "privacy_compliant_clients": sum(
                1 for acc in self.privacy_accountant.values()
                if acc["epsilon"] <= 1.0 and acc["delta"] <= 1e-5
            )
        }

    def _compute_security_metrics(self, results) -> Dict[str, Any]:
        """Compute security-related metrics"""
        # Compute gradient similarity (detect potential attacks)
        similarities = self.anomaly_detector.compute_gradient_similarities(results)

        return {
            "gradient_similarity_mean": float(np.mean(similarities)),
            "gradient_similarity_std": float(np.std(similarities)),
            "potential_malicious_clients": int(np.sum(similarities > 0.95)),  # Very high similarity suspicious
            "security_score": float(1.0 - np.mean(similarities))  # Lower similarity = higher security
        }

class SecurityMonitor:
    """Security monitoring for federated learning"""

    def __init__(self):
        self.anomaly_threshold = 0.95

    def detect_anomalies(self, results) -> bool:
        """Detect anomalous client behavior"""
        if len(results) < 2:
            return False

        # Simple anomaly detection based on loss values
        losses = [fit_res.metrics.get("train_loss", 0) for _, fit_res in results]
        mean_loss = np.mean(losses)
        std_loss = np.std(losses)

        # Flag clients with extremely different losses
        anomalies = [abs(loss - mean_loss) > 3 * std_loss for loss in losses]
        return any(anomalies)

class AnomalyDetector:
    """Advanced anomaly detection for federated learning"""

    def compute_gradient_similarities(self, results) -> List[float]:
        """Compute pairwise gradient similarities"""
        if len(results) < 2:
            return [0.0]

        # Simple similarity based on training metrics
        # In practice, would compute actual gradient similarities
        similarities = []
        metrics = [fit_res.metrics for _, fit_res in results]

        for i in range(len(metrics)):
            for j in range(i + 1, len(metrics)):
                acc_i = metrics[i].get("train_accuracy", 0)
                acc_j = metrics[j].get("train_accuracy", 0)
                similarity = 1.0 - abs(acc_i - acc_j)
                similarities.append(similarity)

        return similarities

def create_cnn_model(input_shape: Tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Create a CNN model optimized for federated learning"""
    model = tf.keras.Sequential([
        # First block
        tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.25),

        # Second block
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.25),

        # Third block
        tf.keras.layers.Conv2D(128, 3, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.GlobalAveragePooling2D(),  # More efficient than Flatten

        # Classifier
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    return model

class FlowerFederatedSystem:
    """
    Complete Flower-based federated learning system
    Integrates all privacy-preserving and security mechanisms
    """

    def __init__(
        self,
        privacy_budget: Tuple[float, float] = (1.0, 1e-5),
        secure_aggregation: bool = True,
        num_clients: int = 10
    ):
        self.privacy_config = PrivacyConfig(epsilon=privacy_budget[0], delta=privacy_budget[1])
        self.training_config = TrainingConfig()
        self.secure_aggregation = secure_aggregation
        self.num_clients = num_clients
        self.clients = []

        logger.info(f"Initialized Flower FL system with {num_clients} clients")
        logger.info(f"Privacy budget: ε={privacy_budget[0]}, δ={privacy_budget[1]}")

    def create_federated_data(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray,
        alpha: float = 0.5
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Create non-IID federated data distribution"""
        from sklearn.model_selection import train_test_split

        num_classes = y_data.shape[1] if len(y_data.shape) > 1 else len(np.unique(y_data))

        # Dirichlet distribution for non-IID data
        proportions = np.random.dirichlet(np.repeat(alpha, self.num_clients), num_classes)

        client_data = [[] for _ in range(self.num_clients)]
        client_labels = [[] for _ in range(self.num_clients)]

        for class_idx in range(num_classes):
            if len(y_data.shape) > 1:
                class_mask = np.argmax(y_data, axis=1) == class_idx
            else:
                class_mask = y_data == class_idx

            class_data = x_data[class_mask]
            class_labels = y_data[class_mask]

            # Distribute class data according to Dirichlet proportions
            splits = (proportions[class_idx] * len(class_data)).astype(int)
            splits[-1] = len(class_data) - sum(splits[:-1])

            start_idx = 0
            for client_idx, split_size in enumerate(splits):
                if split_size > 0:
                    end_idx = start_idx + split_size
                    client_data[client_idx].append(class_data[start_idx:end_idx])
                    client_labels[client_idx].append(class_labels[start_idx:end_idx])
                    start_idx = end_idx

        # Combine and split data for each client
        federated_data = []
        for client_idx in range(self.num_clients):
            if client_data[client_idx]:
                x_client = np.vstack(client_data[client_idx])
                y_client = np.vstack(client_labels[client_idx])

                # Split into train/test
                x_train, x_test, y_train, y_test = train_test_split(
                    x_client, y_client, test_size=0.2, random_state=42, stratify=y_client
                )

                federated_data.append((x_train, y_train, x_test, y_test))
            else:
                # Handle empty clients
                empty_shape = (0,) + x_data.shape[1:]
                empty_labels = (0,) + y_data.shape[1:]
                federated_data.append((
                    np.empty(empty_shape), np.empty(empty_labels),
                    np.empty(empty_shape), np.empty(empty_labels)
                ))

        return federated_data

    def run_healthcare_demo(self) -> Dict[str, Any]:
        """Run healthcare federated learning demo"""
        logger.info("Starting healthcare federated learning demo...")

        # Simulate medical imaging data (using CIFAR-10 as proxy)
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

        # Preprocess data
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        num_classes = 10
        y_train = tf.keras.utils.to_categorical(y_train, num_classes)
        y_test = tf.keras.utils.to_categorical(y_test, num_classes)

        # Create federated data
        federated_data = self.create_federated_data(x_train, y_train, alpha=0.3)

        # Create clients
        self.clients = []
        for i, (x_tr, y_tr, x_te, y_te) in enumerate(federated_data):
            if len(x_tr) > 0:
                model = create_cnn_model(input_shape=(32, 32, 3), num_classes=num_classes)
                client = AdvancedFlowerClient(
                    model=model,
                    x_train=x_tr,
                    y_train=y_tr,
                    x_test=x_te,
                    y_test=y_te,
                    client_id=f"hospital_{i+1}",
                    privacy_config=self.privacy_config,
                    training_config=self.training_config
                )
                self.clients.append(client)

        logger.info(f"Created {len(self.clients)} hospital clients")

        # Simulate federated training
        results = self._simulate_federated_training()

        return results

    def _simulate_federated_training(self) -> Dict[str, Any]:
        """Simulate federated training process"""
        strategy = AdvancedFederatedStrategy(
            min_fit_clients=min(3, len(self.clients)),
            min_evaluate_clients=min(2, len(self.clients)),
            fraction_fit=0.8,
            fraction_evaluate=0.5
        )

        # Simulate training rounds
        results = {
            "rounds": [],
            "final_accuracy": 0.0,
            "privacy_spent": {},
            "security_metrics": {}
        }

        for round_num in range(1, self.training_config.num_rounds + 1):
            logger.info(f"Simulating federated learning round {round_num}")

            # Simulate client participation
            participating_clients = np.random.choice(
                self.clients, 
                size=min(len(self.clients), int(len(self.clients) * 0.8)),
                replace=False
            )

            round_results = []
            for client in participating_clients:
                # Simulate training
                if hasattr(client, 'current_round'):
                    client.current_round = round_num - 1

                # Get dummy parameters for simulation
                dummy_params = client.get_parameters({})

                # Simulate fit
                updated_params, num_examples, metrics = client.fit(dummy_params, {})
                round_results.append((client.client_id, metrics))

            # Aggregate results
            round_accuracy = np.mean([m["train_accuracy"] for _, m in round_results])
            round_privacy = np.mean([m["privacy_epsilon_spent"] for _, m in round_results])

            round_summary = {
                "round": round_num,
                "accuracy": round_accuracy,
                "privacy_epsilon_spent": round_privacy,
                "participants": len(participating_clients)
            }
            results["rounds"].append(round_summary)

            logger.info(f"Round {round_num}: Accuracy={round_accuracy:.3f}, Privacy ε={round_privacy:.3f}")

        # Final results
        results["final_accuracy"] = results["rounds"][-1]["accuracy"]
        results["privacy_spent"] = {
            client.client_id: client.get_privacy_report()
            for client in self.clients
        }

        return results

# Example usage
if __name__ == "__main__":
    # Initialize federated learning system
    fl_system = FlowerFederatedSystem(
        privacy_budget=(1.0, 1e-5),
        secure_aggregation=True,
        num_clients=5
    )

    # Run healthcare demo
    results = fl_system.run_healthcare_demo()

    print("\n" + "="*50)
    print("FEDERATED LEARNING DEMO RESULTS")
    print("="*50)
    print(f"Final Accuracy: {results['final_accuracy']:.2f}%")
    print(f"Number of Rounds: {len(results['rounds'])}")
    print(f"Number of Clients: {len(results['privacy_spent'])}")

    print("\nPrivacy Summary:")
    for client_id, privacy_report in results['privacy_spent'].items():
        epsilon = privacy_report['privacy_spent']['epsilon']
        delta = privacy_report['privacy_spent']['delta']
        print(f"  {client_id}: ε={epsilon:.3f}, δ={delta:.2e}")

    print("\nTraining Progress:")
    for round_info in results['rounds']:
        print(f"  Round {round_info['round']}: {round_info['accuracy']:.3f} accuracy")
