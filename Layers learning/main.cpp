#define _CRT_SECURE_NO_WARNINGS
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <cmath>
#include <ctime>

struct Layer
{
	unsigned int quantity_inputs;
	unsigned int quantity_outputs; // колличество нейронов в слое = колличеству выходов
	std::vector<std::vector<double>> weights;
	std::vector<double> biases;
	Layer(unsigned int in, unsigned int out) : quantity_inputs(in), quantity_outputs(out),
		weights(out, std::vector<double>(in, 0.0)), biases(out, 0.0) {
	}
};

std::vector<Layer> CreateLayers() {
	unsigned int n;
	printf("Enter the number of sizes: ");
	scanf("%u", &n);

	std::vector<unsigned int> sizes;
	printf("Enter %u sizes (The first = 2, the last = 1!): ", n);
	for (int i = 0; i < n; i++) {
		unsigned int size;
		scanf("%u", &size);
		sizes.push_back(size);
	}

	std::vector<Layer> layers;
	for (int i = 0; i < n - 1; i++) {
		layers.emplace_back(sizes[i], sizes[i + 1]);
	}

	for (int i = 0; i < n - 1; i++) {
		double scale = sqrt(1.0 / sizes[i]);
		for (int j = 0; j < sizes[i + 1]; j++) {
			for (int k = 0; k < sizes[i]; k++) {
				double r = (double)rand() / RAND_MAX * 2.0 - 1.0;
				layers[i].weights[j][k] = r * scale;
			}
			layers[i].biases[j] = 0.0;
		}
	}

	return layers;
}

std::vector<Layer> LoadLayers() {

	FILE* file = fopen("./model/LayerInfo.txt", "r");

	if (file == NULL) {
		printf("file not found");
		exit(23);
	}

	std::vector<unsigned int> elements_in_size;
	std::vector<Layer> layers;
	unsigned int n; // число размеров в файле; слоёв будет n−1
	fscanf(file, "%u", &n);

	for (int i = 0; i < n; i++) { //читаем размеры уровней
		unsigned int size; // колличество нейронов/входов/выходов в каждом слое
		fscanf(file, "%u", &size);
		elements_in_size.push_back(size);
	}

	for (int i = 0; i < n - 1; i++) { // слой k соединяет sizes[k] входов с sizes[k+1] нейронами
		layers.emplace_back(elements_in_size[i], elements_in_size[i + 1]);
	}

	for (int i = 0; i < n - 1; i++) {
		for (int j = 0; j < elements_in_size[i + 1]; j++) {
			for (int k = 0; k < elements_in_size[i];k++) {
				double weight;
				fscanf(file, "%lf", &weight);
				layers[i].weights[j][k] = weight;
			}
			double bias;
			fscanf(file, "%lf", &bias);
			layers[i].biases[j] = bias;
		}
	}
	fclose(file);
	return layers;
}

void SaveLayers(const std::vector<Layer>& layers) {
	FILE* file = fopen("./model/LayerInfo.txt", "w");
	if (file == NULL) {
		exit(100);
	}
	fprintf(file, "%zu\n", layers.size() + 1);
	fprintf(file, "%u ", layers[0].quantity_inputs);
	for (int i = 0; i < (int)layers.size(); i++) {
		fprintf(file, "%u ", layers[i].quantity_outputs);
	}
	fprintf(file, "\n");
	for (int i = 0; i < (int)layers.size(); i++) {
		for (int j = 0; j < layers[i].quantity_outputs; j++) {
			for (int k = 0; k < (int)layers[i].weights[j].size(); k++) {
				fprintf(file, "%lf ", layers[i].weights[j][k]);
			}
			fprintf(file, "%lf\n", layers[i].biases[j]);
		}
	}
	fclose(file);
}

 void Work(const std::vector<Layer>& layers, std::vector<std::vector<double>>& activations) {

	for (int i = 0; i < layers.size(); i++) {
		for (int j = 0; j < layers[i].quantity_outputs; j++) {
			double sum = layers[i].biases[j];
			for (int k = 0; k < layers[i].quantity_inputs; k++) {
				sum += layers[i].weights[j][k] * activations[i][k];
			}
			activations[i + 1][j] = 1.0 / (1.0 + exp(-sum));
		}
	}
}

 void Learning(std::vector<Layer>& layers, const std::vector<std::vector<double>>& activations, const std::vector<int>& inputs) {
	 int correct = (inputs[0] == inputs[1]) ? 0 : 1;
	 double lr = 0.5;

	 std::vector<std::vector<double>> deltas;
	 deltas.resize(layers.size());

	 for (int i = 0; i < (int)layers.size(); i++) {
		 deltas[i].resize(layers[i].quantity_outputs);
	 }

	 deltas[layers.size() - 1][0] = (correct - activations[layers.size()][0]) * activations[layers.size()][0] * (1 - activations[layers.size()][0]);

	 for (int i = (int)layers.size() - 2; i >= 0; i--) {
		 for (int j = 0; j < layers[i].quantity_outputs; j++) {
			 double mist = 0.0;
			 for (int k = 0; k < layers[i+1].quantity_outputs; k++) {
				 mist += deltas[i + 1][k] * layers[i + 1].weights[k][j];
			 }
			 deltas[i][j] = mist * activations[i + 1][j] * (1 - activations[i + 1][j]);
		 }
	 }
	 for (int i = 0; i < layers.size(); i++) {
		 for (int j = 0; j < layers[i].quantity_outputs; j++) {
			 for (int k = 0; k < layers[i].quantity_inputs; k++) {
				 layers[i].weights[j][k] += lr * deltas[i][j] * activations[i][k];
			 }
			 layers[i].biases[j] += lr * deltas[i][j];
		 }
	 }
 }

 void ResizeActivations(const std::vector<Layer>& layers, std::vector<std::vector<double>>& activations) {
	 activations.resize(layers.size() + 1);
	 activations[0].resize(layers[0].quantity_inputs);
	 for (int i = 1; i < (int)layers.size() + 1; i++) {
		 activations[i].resize(layers[i - 1].quantity_outputs);
	 }
 }

int main() {
	srand(time(NULL));
	std::vector<Layer> layers;
	std::vector<std::vector<double>> activations;

	FILE* file = fopen("./model/LayerInfo.txt", "r");
	if (file == NULL) {
		printf("Create new weights\n");
		layers = CreateLayers();
		ResizeActivations(layers, activations);
		printf("You have random weights\n");
	}
	else {
		fclose(file);
		printf("Weights loaded\n");
		layers = LoadLayers();
		ResizeActivations(layers, activations);
	}

	int choice = -1;

	while (choice != 0) {
		printf("\n=== MENU ===\n");
		printf("1 - Inference\n");
		printf("2 - Training\n");
		printf("3 - Show weights\n");
		printf("4 - Recreate weights\n");
		printf("0 - Exit\n");
		printf("Choose: ");
		scanf("%d", &choice);

		if (choice == 1) {
			printf("\n-> Inference tab\n");
			int inf1 = -1, inf2 = -1;
			while (true) {
				printf("Enter two 1 or 0 separated by a space (2 - exit): ");
				scanf("%d", &inf1);
				if (inf1 == 2) break;
				else if (inf1 == 1 || inf1 == 0)
				{
					activations[0][0] = inf1;
					scanf("%d", &inf2);
					if (inf2 == 1 || inf2 == 0) {
						activations[0][1] = inf2;
						Work(layers, activations);
						int pred = (activations[layers.size()][0] > 0.5) ? 1 : 0;
						
						printf("output raw: %lf, pred: %d\n", activations[layers.size()][0], pred);
					}
					else if(inf2 == 2) break;
					else {
						printf("wrong input\n");
					}
				}
				else {
					printf("wrong input\n");
				}
				

			}
		}
		else if (choice == 2) {
			printf("-> Training tab\n");
			printf("How many generations * 500?\n");
			printf("Training...\n");
			int n;
			scanf("%d", &n);
			n *= 500;

			int O = 0;

			while (O < n) {
				std::vector<int> inputs{ rand() % 2 , rand() % 2 };
				for (int i = 0; i < inputs.size(); i++) {
					activations[0][i] = (double)inputs[i];
				}
				Work(layers, activations);
				Learning(layers, activations, inputs);

				O++;

			}
			SaveLayers(layers);
			printf("Done\n");
		}
		else if (choice == 3) {
			printf("\nWeights (weight1, weight2, ... , bias): \n\n");
			for (int i = 0; i < (int)layers.size(); i++) {
				for (int j = 0; j < layers[i].quantity_outputs; j++) {
					for (int k = 0; k < layers[i].quantity_inputs;k++) {
						printf("%lf ", layers[i].weights[j][k]);
					}
					printf("%lf\n", layers[i].biases[j]);
				}
			}
		}
		else if (choice == 4) {
			printf("\n-> The weights were removed\n");
			layers = CreateLayers();
			ResizeActivations(layers, activations);
			printf("-> Weights randomly assigned\n");
			SaveLayers(layers);
		}
		else if (choice == 0) {
			printf("Bye\n");
		}
		else {
			printf("\nUnknown option\n");
		}
	}

	return 0;
}