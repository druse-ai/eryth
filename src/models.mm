// The table of model units (models.h).
#include "models.h"
#include "glimmer.h"
#include "breeze.h"

static const ModelUnit kUnits[] = {
  {"muse_glimmer", is_glimmer, glimmer_main},
  {"breeze_tts", is_breeze, breeze_main},
};

const ModelUnit* model_unit_for(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) != "--model") continue;
    for (const ModelUnit& u : kUnits)
      if (u.matches(argv[i + 1])) return &u;
    return nullptr;
  }
  return nullptr;
}
