// Print which ROCr memory path a process really gets: SVM on/off and XNACK on/off.
// Run it with the same environment as each A/B arm (HSA_USE_SVM, HSA_XNACK, HIP_VISIBLE_DEVICES ...):
// an env switch that the runtime ignores is a silent no-op arm.
//
//   gcc -O2 scripts/hsa_mode.c -I/opt/rocm/include -L/opt/rocm/lib -lhsa-runtime64 -o hsa_mode
//   ./hsa_mode; HSA_USE_SVM=0 ./hsa_mode; HSA_XNACK=1 ./hsa_mode
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdint.h>

static int gpus = 0;

static hsa_status_t count_gpu(hsa_agent_t a, void *data) {
  hsa_device_type_t t;
  char name[64] = {0};
  (void)data;
  if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS && t == HSA_DEVICE_TYPE_GPU) {
    hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name);
    printf("gpu_agent %d %s\n", gpus++, name);
  }
  return HSA_STATUS_SUCCESS;
}

int main(void) {
  bool svm = false, xnack = false;
  if (hsa_init() != HSA_STATUS_SUCCESS) { fprintf(stderr, "hsa_init failed\n"); return 1; }
  hsa_status_t s1 = hsa_system_get_info((hsa_system_info_t)HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED, &svm);
  hsa_status_t s2 = hsa_system_get_info((hsa_system_info_t)HSA_AMD_SYSTEM_INFO_XNACK_ENABLED, &xnack);
  hsa_iterate_agents(count_gpu, NULL);
  printf("svm_supported=%d (status %d) xnack_enabled=%d (status %d) gpu_agents=%d\n", svm, s1, xnack, s2, gpus);
  hsa_shut_down();
  return (s1 == HSA_STATUS_SUCCESS && s2 == HSA_STATUS_SUCCESS) ? 0 : 1;
}
