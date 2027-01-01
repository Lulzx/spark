#include "spark.h"
#include <assert.h>
#include <string.h>

int main(void) {
    const char *sources[] = {"arrays load 0 store 0 0", "load 0 store 0 0"};
    spark_pack *pack = spark_open("packs/sm80.pack");
    assert(pack);
    assert(!spark_compile(NULL, sources[0]));
    assert(!spark_compile(pack, NULL));
    assert(!spark_link(pack, sources, (size_t)-1));
    assert(!spark_link(pack, (const char *[]){sources[0], NULL}, 2));
    assert(strstr(spark_error(), "missing source"));
    spark_image *one = spark_compile(pack, sources[0]);
    spark_image *both = spark_link(pack, sources, 2);
    spark_close(pack);
    assert(one && both);
    assert(spark_size(both) > spark_size(one));
    assert(!memcmp(spark_data(one), "\177ELF", 4));
    spark_free(one);
    assert(!memcmp(spark_data(both), "\177ELF", 4));
    spark_free(both);
    spark_free(NULL);
    spark_close(NULL);
    return 0;
}
