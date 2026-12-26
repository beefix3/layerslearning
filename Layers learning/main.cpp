#define _CRT_SECURE_NO_WARNINGS
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <cmath>
#include <ctime>
#include <windows.h>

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
			if (i == (int)layers.size() - 1)
			{
				activations[i + 1][j] = tanh(sum);
			}
			else {
				activations[i + 1][j] = 1.0 / (1.0 + exp(-sum));
			}
		}
	}
}

 void Learning(std::vector<Layer>& layers, const std::vector<std::vector<double>>& activations, const std::vector<double>& target, double lr) {

	 std::vector<std::vector<double>> deltas;
	 deltas.resize(layers.size());
	 
	 for (int i = 0; i < (int)layers.size(); i++) {
		 deltas[i].resize(layers[i].quantity_outputs);
	 }
	 for(int i = 0; i < layers.back().quantity_outputs; i++)
	 {
		 deltas[layers.size() - 1][i] = (target[i] - activations[layers.size()][i]) * (1 - (activations[layers.size()][i] * activations[layers.size()][i]));
	 }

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

 void Render(double x, double y, double gx, double gy) {
	 printf("\033[2J\033[H");
	 for (int row = 0; row < 20; row++) {
		 for (int col = 0; col < 20; col++) {
			 int ax = (int)x, ay = (int)y;
			 int gxi = (int)gx, gyi = (int)gy;
			 if (col == ax && row == ay)      printf("A");
			 else if (col == gxi && row == gyi) printf("G");
			 else                              printf(".");
		 }
		 printf("\n");
	 }
 }

int main() {
	srand(time(NULL));
	double lr = 0.5;
	std::vector<Layer> layers;
	std::vector<std::vector<double>> activations;
	std::vector<double> target;
	target.resize(2);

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

			double x = rand() % 20, y = rand() % 20;
			double gx = rand() % 20, gy = rand() % 20;

			for (int i = 0; i < 20; i ++) {
				double dx = gx - x, dy = gy - y;
				double len = sqrt(dx * dx + dy * dy);
				if (len < 0.5) { printf("Reached!\n"); break; }

				// вход: позиция и цель (нормализованные)
				activations[0][0] = x / 20.0;
				activations[0][1] = y / 20.0;
				activations[0][2] = gx / 20.0;
				activations[0][3] = gy / 20.0;

				Work(layers, activations);

				double vx = activations[layers.size()][0];
				double vy = activations[layers.size()][1];
				x += vx;
				y += vy;

				Render(x, y, gx, gy);
				Sleep(500);
			}
				

			
		}
		else if (choice == 2) {
			printf("-> Training tab\n");
			printf("How many generations * 500?\n");
			int n;
			scanf("%d", &n);
			n *= 500;

			int O = 0;
			printf("Training...\n");
			while (O < n) {
				std::vector<int> goal { rand() % 20 , rand() % 20 };
				std::vector<int> pos { rand() % 20 , rand() % 20 };
				
				activations[0][0] = (double)pos[0] / 20.0;
				activations[0][1] = (double)pos[1] / 20.0;
				activations[0][2] = (double)goal[0] / 20.0;
				activations[0][3] = (double)goal[1] / 20.0;

				if (pos[0] < goal[0]) {
					target[0] = (1.0);
				}
				else if (pos[0] == goal[0])
				{
					target[0] = (0.0);
				}
				else
				{
					target[0] = (-1.0);
				}

				if (pos[1] < goal[1]) {
					target[1] = (1.0);
				}
				else if (pos[1] == goal[1])
				{
					target[1] = (0.0);
				}
				else
				{
					target[1] = (-1.0);
				}

				Work(layers, activations);
				Learning(layers, activations, target, lr);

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