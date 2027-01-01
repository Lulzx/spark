#ifndef SPARK_H
#define SPARK_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct spark_pack spark_pack;
typedef struct spark_image spark_image;

/* Open a trusted pack once. Calls may share it across threads. Wait for
   all calls to finish before closing. All strings are NUL-terminated. */
spark_pack *spark_open(const char *path);
void spark_close(spark_pack *pack);

/* Both return independent, caller-owned images. Link always uses numbered
   entry points, even for a single fixed-layout program. */
spark_image *spark_compile(const spark_pack *pack, const char *source);
spark_image *spark_link(const spark_pack *pack, const char *const *sources, size_t count);

/* Data stays valid until spark_free, even after spark_close. Both release
   functions accept NULL. */
const unsigned char *spark_data(const spark_image *image);
size_t spark_size(const spark_image *image);
void spark_free(spark_image *image);

/* On NULL from open, compile or link, read the diagnostic before the next
   such call on this thread. The string belongs to the library. */
const char *spark_error(void);

#ifdef __cplusplus
}
#endif
#endif
