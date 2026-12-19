// Model units: a model other than Qwen4-35B-A3B (the engine in engine*.mm) is a unit with its own engine, kernels and
// command line, picked by the model_type of the --model dir's config.json. Adding a model adds a row to the table
// in models.mm; nothing else in main.mm changes.
#pragma once
#include <string>

struct ModelUnit {
  const char* model_type;                  // config.json model_type
  bool (*matches)(const std::string& dir); // the dir holds this model
  int (*cli)(int argc, char** argv);       // `eryth --model DIR ...` for it
};
// the unit for the --model dir on this command line; nullptr: none given, or the Qwen4 engine's model
const ModelUnit* model_unit_for(int argc, char** argv);
