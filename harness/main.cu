// Generic driver: calls run_spec() from the linked spec file and reports.
#include <cstdio>

extern "C" int run_spec();

int main() {
    int rc = run_spec();
    if (rc == 0) {
        printf("PASS\n");
        return 0;
    }
    printf("FAIL (rc=%d)\n", rc);
    return 1;
}
