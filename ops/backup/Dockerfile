FROM postgres:15.20-alpine
RUN apk add --no-cache sqlite
COPY --chmod=755 backup.sh /backup.sh
ENTRYPOINT ["sh", "/backup.sh"]
CMD ["loop"]
