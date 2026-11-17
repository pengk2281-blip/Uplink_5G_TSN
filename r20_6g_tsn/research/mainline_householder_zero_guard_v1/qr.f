C     Private LSI QR wrapper. Never assumes zeros without eligibility.
      SUBROUTINE lsi_qr_guarded(e,LE,me,n,f)
      INTEGER LE,me,n,i,j,k,ok,valid,updated,tail,first
      DOUBLE PRECISION e(LE,n),f(LE),t,b,sm,v,one,ZERO
      DATA one,ZERO /1.0d0,0.0d0/
      CALL native_guard_matrix(e,LE,me,n,ok)
      DO 90 i=1,n
         j=MIN(i+1,n)
         IF(ok.EQ.0.OR.i+1.GT.me.OR.n-i.LE.0) THEN
            CALL h12(1,i,i+1,me,e(1,i),1,t,e(1,j),1,LE,n-i)
            GOTO 80
         ENDIF
C        Frozen construction, with no application to C yet.
         CALL h12(1,i,i+1,me,e(1,i),1,t,e(1,j),1,LE,0)
         IF(ABS(e(i,i)).LE.ZERO) GOTO 80
         first=i+1
         CALL native_guard_finite(t,valid)
         IF(valid.EQ.0) GOTO 70
         b=t*e(i,i)
         IF(b.GE.ZERO) GOTO 80
         b=one/b
         CALL native_guard_finite(b,valid)
         IF(valid.EQ.0) GOTO 70
         DO 60 k=i+1,n
            first=k
            updated=0
            sm=e(i,k)*t
            CALL native_guard_finite(sm,valid)
            IF(valid.EQ.0) GOTO 70
            IF(sm.EQ.ZERO) GOTO 50
            sm=sm*b
            CALL native_guard_finite(sm,valid)
            IF(valid.EQ.0) GOTO 70
            v=sm*t
            CALL native_guard_finite(v,valid)
            IF(valid.EQ.0) GOTO 70
            v=e(i,k)+v
            CALL native_guard_finite(v,valid)
            IF(valid.EQ.0) GOTO 70
            e(i,k)=v
            updated=1
            CALL native_guard_clean(v,valid)
            IF(valid.EQ.0) THEN
               ok=0
               CALL native_guard_invalidate()
            ENDIF
   50       tail=me-i
            CALL native_guard_skip(tail,updated)
            IF(ok.EQ.0.AND.k.LT.n) THEN
               first=k+1
               GOTO 70
            ENDIF
   60    CONTINUE
         GOTO 80
C        Construction already happened. Apply exactly via original H2.
   70    CALL native_guard_fallback()
         ok=0
         CALL h12(2,i,i+1,me,e(1,i),1,t,e(1,first),1,LE,
     .            n-first+1)
   80    CALL h12(2,i,i+1,me,e(1,i),1,t,f,1,1,1)
   90 CONTINUE
      END
