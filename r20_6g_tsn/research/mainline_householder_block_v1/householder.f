C     Only the LSI disjoint-column mode=1 call uses this wrapper.
C     Each column retains the frozen scalar multiply/add sequence.
      SUBROUTINE h12_block4(mode,lpivot,l1,m,u,iue,up,c,
     .                      ice,icv,ncv)
      INTEGER mode,lpivot,l1,m,iue,ice,icv,ncv,j,i,p1,p2,p3,p4
      INTEGER r1,r2,r3,r4,left
      DOUBLE PRECISION u(iue,*),up,c(*),b,s1,s2,s3,s4,ui,ZERO,one
      LOGICAL q1,q2,q3,q4
      DATA ZERO,one /0.0d0,1.0d0/

      IF(mode.NE.1.OR.iue.NE.1.OR.ice.NE.1.OR.icv.LT.m.OR.
     .   ncv.LT.4) THEN
         CALL h12(mode,lpivot,l1,m,u,iue,up,c,ice,icv,ncv)
         RETURN
      ENDIF
      IF(lpivot.LE.0.OR.lpivot.GE.l1.OR.l1.GT.m) RETURN
      CALL h12(mode,lpivot,l1,m,u,iue,up,c,ice,icv,0)
      IF(ABS(u(1,lpivot)).LE.ZERO) RETURN
      b=up*u(1,lpivot)
      IF(b.GE.ZERO) RETURN
      b=one/b
      j=1
   10 IF(j+3.GT.ncv) GOTO 40
      p1=lpivot+(j-1)*icv
      p2=p1+icv
      p3=p2+icv
      p4=p3+icv
      s1=c(p1)*up
      s2=c(p2)*up
      s3=c(p3)*up
      s4=c(p4)*up
      r1=l1+(j-1)*icv
      r2=r1+icv
      r3=r2+icv
      r4=r3+icv
      DO 20 i=l1,m
         ui=u(1,i)
         s1=s1+c(r1)*ui
         s2=s2+c(r2)*ui
         s3=s3+c(r3)*ui
         s4=s4+c(r4)*ui
         r1=r1+1
         r2=r2+1
         r3=r3+1
         r4=r4+1
   20 CONTINUE
      q1=s1.NE.ZERO
      q2=s2.NE.ZERO
      q3=s3.NE.ZERO
      q4=s4.NE.ZERO
      IF(q1) THEN
         s1=s1*b
         c(p1)=c(p1)+s1*up
      ENDIF
      IF(q2) THEN
         s2=s2*b
         c(p2)=c(p2)+s2*up
      ENDIF
      IF(q3) THEN
         s3=s3*b
         c(p3)=c(p3)+s3*up
      ENDIF
      IF(q4) THEN
         s4=s4*b
         c(p4)=c(p4)+s4*up
      ENDIF
      r1=l1+(j-1)*icv
      r2=r1+icv
      r3=r2+icv
      r4=r3+icv
      DO 30 i=l1,m
         ui=u(1,i)
         IF(q1) c(r1)=c(r1)+s1*ui
         IF(q2) c(r2)=c(r2)+s2*ui
         IF(q3) c(r3)=c(r3)+s3*ui
         IF(q4) c(r4)=c(r4)+s4*ui
         r1=r1+1
         r2=r2+1
         r3=r3+1
         r4=r4+1
   30 CONTINUE
      j=j+4
      GOTO 10
   40 left=ncv-j+1
      IF(left.GT.0) CALL h12(2,lpivot,l1,m,u,iue,up,
     .                     c(1+(j-1)*icv),ice,icv,left)
      END
