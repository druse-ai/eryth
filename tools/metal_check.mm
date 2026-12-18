// Compile build/kernels.metal (src/kernels.metal + src/kernels_sg.metal, made by build.sh) the way the engine does
// (runtime compile, same macros; src/engine_load.mm) without loading a model: a syntax and type check for Macs
// without the offline Metal toolchain. Compiles 4- and 8-bit, KV 16 and 8, and the Metal 4 tensor-op library when
// the GPU has it. No kernel runs.
// build: clang++ -std=c++17 -fobjc-arc tools/metal_check.mm -framework Metal -framework Foundation -o build/metal_check
// usage: MC_DEFS="$(build/eryth shape-macros [DIR]) [-DA=1 ...]" build/metal_check build/kernels.metal [DX]
// (MC_DEFS: macros as -DA=1 or A=1, separated by spaces or commas; the shape macros are required)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 2) { fprintf(stderr, "usage: metal_check kernels.metal [DX]\n"); return 2; }
    NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
    if (!src) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    int dx = argc > 2 ? (int)strtol(argv[2], nullptr, 0) : 0x721301;
    int bad = 0;
    for (int bits : {4, 8})
      for (int kv8 : {0, 1})
        for (int nax : {0, 1}) {
          NSMutableDictionary* m = @{@"MODEL_BITS" : @(bits), @"NSG" : @4, @"EXP" : @0, @"GUSG" : @4, @"GUR" : @2, @"MDSG" : @8,
                                     @"HSPLIT" : @4, @"KV8" : @(kv8), @"KS" : @64, @"BK8" : @(kv8), @"QBK" : @32, @"DX" : @(dx)}.mutableCopy;
          if (const char* defs = getenv("MC_DEFS"))  // the shape macros and any others
            for (NSString* kv0 in [@(defs) componentsSeparatedByCharactersInSet:[NSCharacterSet characterSetWithCharactersInString:@", "]]) {
              NSString* kv = [kv0 hasPrefix:@"-D"] ? [kv0 substringFromIndex:2] : kv0;
              NSArray* p = [kv componentsSeparatedByString:@"="];
              if (p.count == 2) m[p[0]] = @([p[1] intValue]);
            }
          MTLCompileOptions* o = [MTLCompileOptions new];
          o.mathMode = MTLMathModeSafe;
          o.languageVersion = MTLLanguageVersion3_2;
          if (nax) { m[@"NAX"] = @1; m[@"NAXONLY"] = @1; m[@"NBK"] = @32; o.languageVersion = (MTLLanguageVersion)((4 << 16) + 0); }
          o.preprocessorMacros = m;
          NSError* err = nil;
          id<MTLLibrary> l = [dev newLibraryWithSource:src options:o error:&err];
          printf("bits %d kv8 %d nax %d: %s (%lu functions)\n", bits, kv8, nax, l ? "ok" : "FAILED",
                 l ? (unsigned long)l.functionNames.count : 0ul);
          if (!l) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); ++bad; }
        }
    return bad ? 1 : 0;
  }
}
